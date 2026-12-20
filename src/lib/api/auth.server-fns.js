import { createServerFn } from '@tanstack/react-start'
import { z } from 'zod'

import { isRecoverableSignOutError } from '@/lib/auth-flow-errors'
import {
  ApiError,
  getCurrentSession,
  requireRole,
  requireUser,
  throwIfError,
} from '@/lib/server/authz.server'

const PASSWORD_MAX = 72
const NEW_PASSWORD_MIN = 8

function throwSafeAuthError(error, fallback) {
  if (!error) return

  const message = error.message ?? ''
  const code = error.code ?? ''

  if (
    code === 'same_password' ||
    /different from the old password|same password/i.test(message)
  ) {
    throw new ApiError('Kata sandi baru harus berbeda dari kata sandi saat ini.', 400)
  }

  if (
    code === 'weak_password' ||
    /password.*(weak|least|short|character|easy|pwned)/i.test(message)
  ) {
    throw new ApiError('Kata sandi baru terlalu lemah. Gunakan minimal 8 karakter.', 400)
  }

  if (code === 'over_request_rate_limit' || /rate limit|too many requests/i.test(message)) {
    throw new ApiError('Terlalu banyak percobaan. Coba lagi beberapa saat lagi.', 429)
  }

  if (
    /invalid login credentials/i.test(message) ||
    code === 'invalid_credentials'
  ) {
    throw new ApiError('Kata sandi saat ini salah.', 400)
  }

  throw new ApiError(fallback, 400)
}

/** Session + profil pengguna yang sedang login (null bila belum login). */
export const getSession = createServerFn({ method: 'GET' }).handler(async () => {
  const { user, profile } = await getCurrentSession()
  return { user, profile }
})

export const signIn = createServerFn({ method: 'POST' })
  .validator(
    z.object({
      email: z.email().transform((value) => value.trim().toLowerCase()),
      password: z.string().min(6),
    }),
  )
  .handler(async ({ data }) => {
    const { getSupabaseServerClient } = await import(
      '../../../lib/supabase-server.js'
    )
    const supabase = getSupabaseServerClient()

    const { data: authData, error } = await supabase.auth.signInWithPassword({
      email: data.email,
      password: data.password,
    })

    throwIfError(error, 'Email atau password salah')

    const {
      data: { user },
    } = await supabase.auth.getUser()

    const { data: profile, error: profileError } = await supabase
      .from('profiles')
      .select('id, full_name, phone, role, created_at')
      .eq('id', authData.user.id)
      .maybeSingle()

    if (profileError || !profile) {
      await supabase.auth.signOut()
      throw new ApiError('Profil akun tidak ditemukan. Hubungi admin laundry.', 403)
    }

    return {
      user: { id: user?.id ?? authData.user.id, email: user?.email ?? data.email },
      profile,
    }
  })

/**
 * Employee membuatkan akun pelanggan yang belum punya akun (walk-in).
 * Owner tidak memiliki akses ke fungsi ini. Memakai Admin API karena employee
 * tidak boleh menginsert auth.users ataupun profil orang lain lewat RLS.
 * Trigger handle_new_user() mengisi profil dengan role 'customer' otomatis.
 *
 * Kata sandi sementara dikembalikan HANYA sekali pada respons ini.
 */
export const createCustomerByStaff = createServerFn({ method: 'POST' })
  .validator(
    z.object({
      fullName: z.string().trim().min(2).max(150),
      email: z.email().transform((value) => value.trim().toLowerCase()),
      phone: z.string().trim().max(30).optional(),
    }),
  )
  .handler(async ({ data }) => {
    await requireRole('employee')

    const { getSupabaseAdminClient } = await import(
      '../../../lib/supabase-admin.js'
    )
    const { randomBytes } = await import('node:crypto')
    const admin = getSupabaseAdminClient()

    const temporaryPassword = `${randomBytes(9).toString('base64url')}Aa1!`

    const { data: created, error } = await admin.auth.admin.createUser({
      email: data.email,
      password: temporaryPassword,
      email_confirm: true,
      user_metadata: {
        full_name: data.fullName.trim(),
        phone: data.phone?.trim() || null,
      },
    })

    if (error) {
      const isDuplicate =
        error.code === 'email_exists' ||
        /already|registered|exists/i.test(error.message ?? '')
      throw new ApiError(
        isDuplicate ? 'Email sudah digunakan' : 'Gagal membuat akun pelanggan',
        400,
      )
    }

    if (!created.user) {
      throw new ApiError('Gagal membuat akun pelanggan', 400)
    }

    const { data: profile, error: profileError } = await admin
      .from('profiles')
      .select('id, full_name, phone, role, created_at')
      .eq('id', created.user.id)
      .maybeSingle()

    if (profileError || !profile || profile.role !== 'customer') {
      await admin.auth.admin.deleteUser(created.user.id).catch(() => {})
      throw new ApiError('Profil pelanggan gagal dibuat', 400)
    }

    return { ...profile, email: created.user.email, temporaryPassword }
  })

/** Daftar akun owner dan karyawan beserta status akun. Owner saja. */
export const listStaff = createServerFn({ method: 'GET' }).handler(async () => {
  const { supabase } = await requireRole('owner')
  const { data, error } = await supabase
    .from('profiles')
    .select('id, full_name, phone, role, created_at')
    .in('role', ['owner', 'employee'])
    .order('full_name', { ascending: true })

  throwIfError(error, 'Gagal memuat karyawan')

  const staffProfiles = data ?? []
  if (staffProfiles.length === 0) return []

  const { getSupabaseAdminClient } = await import(
    '../../../lib/supabase-admin.js'
  )
  const admin = getSupabaseAdminClient()
  const usersById = new Map()
  const batchSize = 10

  for (let index = 0; index < staffProfiles.length; index += batchSize) {
    const batch = staffProfiles.slice(index, index + batchSize)
    const results = await Promise.all(
      batch.map((profile) => admin.auth.admin.getUserById(profile.id)),
    )
    for (const result of results) {
      if (result.error) {
        throw new ApiError('Gagal memuat data akun karyawan.', 500)
      }
      if (result.data?.user) {
        usersById.set(result.data.user.id, result.data.user)
      }
    }
  }

  return staffProfiles.map((profile) => {
    const user = usersById.get(profile.id)
    return {
      ...profile,
      email: user?.email ?? '',
      isActive:
        Boolean(user?.email_confirmed_at ?? user?.confirmed_at) &&
        (!user?.banned_until || new Date(user.banned_until).getTime() <= Date.now()),
    }
  })
})

/** Owner membuat akun karyawan; role dan kredensial ditetapkan server. */
export const createEmployeeByOwner = createServerFn({ method: 'POST' })
  .validator(
    z.object({
      fullName: z.string().trim().min(2).max(150),
      email: z.email().transform((value) => value.trim().toLowerCase()),
      phone: z.string().trim().max(30).optional(),
    }),
  )
  .handler(async ({ data }) => {
    await requireRole('owner')

    const { randomBytes } = await import('node:crypto')
    const { getSupabaseAdminClient } = await import(
      '../../../lib/supabase-admin.js'
    )
    const admin = getSupabaseAdminClient()
    const temporaryPassword = `${randomBytes(12).toString('base64url')}Aa1!`
    const { data: created, error } = await admin.auth.admin.createUser({
      email: data.email,
      password: temporaryPassword,
      email_confirm: true,
      user_metadata: {
        full_name: data.fullName.trim(),
        phone: data.phone?.trim() || null,
      },
    })

    if (error) {
      const isDuplicate =
        error.code === 'email_exists' || /already|registered|exists/i.test(error.message ?? '')
      throw new ApiError(
        isDuplicate ? 'Email sudah digunakan.' : 'Gagal membuat akun karyawan.',
        400,
      )
    }

    if (!created.user) throw new ApiError('Gagal membuat akun karyawan.', 400)

    const { data: profile, error: profileError } = await admin
      .from('profiles')
      .update({ role: 'employee' })
      .eq('id', created.user.id)
      .select('id, full_name, phone, role, created_at')
      .maybeSingle()

    if (profileError || !profile || profile.role !== 'employee') {
      const { error: rollbackError } = await admin.auth.admin.deleteUser(created.user.id)
      throw new ApiError(
        rollbackError
          ? 'Profil karyawan gagal dibuat. Hubungi administrator untuk memeriksa akun baru.'
          : 'Profil karyawan gagal dibuat. Akun baru sudah dibatalkan.',
        500,
      )
    }

    return {
      ...profile,
      email: created.user.email ?? data.email,
      isActive: true,
      temporaryPassword,
    }
  })

/** Owner menghapus akun karyawan; akun owner dan karyawan dengan riwayat transaksi ditolak. */
export const deleteEmployeeByOwner = createServerFn({ method: 'POST' })
  .validator(z.object({ id: z.uuid() }))
  .handler(async ({ data }) => {
    const { user } = await requireRole('owner')

    if (data.id === user.id) {
      throw new ApiError('Akun owner tidak dapat dihapus.', 403)
    }

    const { getSupabaseAdminClient } = await import(
      '../../../lib/supabase-admin.js'
    )
    const admin = getSupabaseAdminClient()

    const { data: profile, error: profileError } = await admin
      .from('profiles')
      .select('id, full_name, role')
      .eq('id', data.id)
      .maybeSingle()

    if (profileError) {
      throw new ApiError('Gagal memeriksa akun karyawan.', 500)
    }
    if (!profile) {
      throw new ApiError('Akun karyawan tidak ditemukan.', 404)
    }
    if (profile.role !== 'employee') {
      throw new ApiError('Hanya akun karyawan yang dapat dihapus.', 403)
    }

    const [ordersResult, paymentsResult, historyResult] = await Promise.all([
      admin
        .from('orders')
        .select('id', { count: 'exact', head: true })
        .or(`employee_id.eq.${data.id},customer_id.eq.${data.id}`),
      admin
        .from('payments')
        .select('id', { count: 'exact', head: true })
        .eq('recorded_by', data.id),
      admin
        .from('order_status_history')
        .select('id', { count: 'exact', head: true })
        .eq('changed_by', data.id),
    ])

    if (ordersResult.error || paymentsResult.error || historyResult.error) {
      throw new ApiError('Gagal memeriksa riwayat transaksi karyawan.', 500)
    }

    const hasTransactionHistory =
      (ordersResult.count ?? 0) +
        (paymentsResult.count ?? 0) +
        (historyResult.count ?? 0) >
      0

    if (hasTransactionHistory) {
      throw new ApiError(
        'Akun karyawan tidak dapat dihapus karena sudah tercatat pada riwayat pesanan atau pembayaran.',
        409,
      )
    }

    const { error: deleteError } = await admin.auth.admin.deleteUser(data.id)
    if (deleteError) {
      const hasForeignKeyError =
        deleteError.code === '23503' ||
        /foreign key|violates/i.test(deleteError.message ?? '')
      throw new ApiError(
        hasForeignKeyError
          ? 'Akun karyawan tidak dapat dihapus karena sudah tercatat pada riwayat transaksi.'
          : 'Gagal menghapus akun karyawan.',
        hasForeignKeyError ? 409 : 500,
      )
    }

    return { id: profile.id, fullName: profile.full_name }
  })

export const signOut = createServerFn({ method: 'POST' }).handler(async () => {
  const { getSupabaseServerClient } = await import(
    '../../../lib/supabase-server.js'
  )
  const supabase = getSupabaseServerClient()

  const { error } = await supabase.auth.signOut()
  if (!isRecoverableSignOutError(error)) {
    throwIfError(error, 'Gagal keluar')
  }

  return { ok: true }
})

export const changeMyPassword = createServerFn({ method: 'POST' })
  .validator(
    z
      .object({
        currentPassword: z.string().min(1).max(PASSWORD_MAX),
        newPassword: z.string().min(NEW_PASSWORD_MIN).max(PASSWORD_MAX),
        confirmPassword: z.string().min(1).max(PASSWORD_MAX),
      })
      .superRefine((value, ctx) => {
        if (value.newPassword !== value.confirmPassword) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['confirmPassword'],
            message: 'Konfirmasi kata sandi tidak cocok.',
          })
        }
        if (value.newPassword === value.currentPassword) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['newPassword'],
            message: 'Kata sandi baru harus berbeda dari kata sandi saat ini.',
          })
        }
      }),
  )
  .handler(async ({ data }) => {
    const { supabase, user } = await requireUser()

    if (!user.email) {
      throw new ApiError('Akun tidak memiliki email untuk verifikasi.', 400)
    }

    const { error: verifyError } = await supabase.auth.signInWithPassword({
      email: user.email,
      password: data.currentPassword,
    })
    if (verifyError) {
      throwSafeAuthError(verifyError, 'Kata sandi saat ini salah.')
      throw new ApiError('Kata sandi saat ini salah.', 400)
    }

    const { error } = await supabase.auth.updateUser({
      password: data.newPassword,
    })
    if (error) {
      throwSafeAuthError(error, 'Gagal memperbarui kata sandi.')
    }

    return { ok: true }
  })

export const updateMyProfile = createServerFn({ method: 'POST' })
  .validator(
    z.object({
      fullName: z.string().trim().min(2).max(150).optional(),
      phone: z.string().trim().max(30).nullable().optional(),
    }),
  )
  .handler(async ({ data }) => {
    const { supabase, user } = await requireUser()

    const patch = {}
    if (data.fullName !== undefined) patch.full_name = data.fullName
    if (data.phone !== undefined) patch.phone = data.phone

    const { data: profile, error } = await supabase
      .from('profiles')
      .update(patch)
      .eq('id', user.id)
      .select('id, full_name, phone, role, created_at')
      .single()

    throwIfError(error, 'Gagal memperbarui profil')
    return profile
  })
