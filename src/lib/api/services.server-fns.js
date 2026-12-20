import { createServerFn } from '@tanstack/react-start'
import { z } from 'zod'

import { ApiError, requireRole, requireUser, throwIfError } from '@/lib/server/authz.server'
import { SERVICE_UNITS } from '@/lib/constants'
import { roundMoney, toNumber } from '@/lib/money'

const serviceColumns = 'id, name, description, unit, price, is_active, created_at'

function normalizeService(service) {
  if (!service) return null
  const { is_active: isActive, ...rest } = service
  return { ...rest, isActive, price: toNumber(service.price) }
}

/** Daftar layanan aktif — bisa dibaca semua pengguna yang login. */
export const listServices = createServerFn({ method: 'GET' }).handler(
  async () => {
    const { supabase } = await requireUser()

    const { data, error } = await supabase
      .from('services')
      .select(serviceColumns)
      .eq('is_active', true)
      .order('name', { ascending: true })

    throwIfError(error, 'Gagal memuat layanan')
    return (data ?? []).map(normalizeService)
  },
)

/** Daftar seluruh layanan (termasuk nonaktif) — owner saja. */
export const listAllServices = createServerFn({ method: 'GET' }).handler(
  async () => {
    const { supabase } = await requireRole('owner')

    const { data, error } = await supabase
      .from('services')
      .select(serviceColumns)
      .order('name', { ascending: true })

    throwIfError(error, 'Gagal memuat layanan')
    return (data ?? []).map(normalizeService)
  },
)

export const getService = createServerFn({ method: 'GET' })
  .validator(z.object({ id: z.uuid() }))
  .handler(async ({ data }) => {
    const { supabase } = await requireUser()

    const { data: service, error } = await supabase
      .from('services')
      .select(serviceColumns)
      .eq('id', data.id)
      .maybeSingle()

    throwIfError(error, 'Gagal memuat layanan')
    return normalizeService(service)
  })

export const createService = createServerFn({ method: 'POST' })
  .validator(
    z.object({
      name: z.string().trim().min(2).max(150),
      description: z.string().trim().max(1000).nullable().optional(),
      unit: z.enum(SERVICE_UNITS),
      price: z.number().positive().max(9999999999.99).multipleOf(0.01),
      isActive: z.boolean().default(true),
    }),
  )
  .handler(async ({ data }) => {
    const { supabase } = await requireRole('owner')

    const { data: service, error } = await supabase
      .from('services')
      .insert({
        name: data.name.trim(),
        description: data.description?.trim() || null,
        unit: data.unit,
        price: roundMoney(data.price),
        is_active: data.isActive,
      })
      .select(serviceColumns)
      .single()

    throwIfError(error, 'Gagal menambah layanan')
    return normalizeService(service)
  })

export const updateService = createServerFn({ method: 'POST' })
  .validator(
    z.object({
      id: z.uuid(),
      name: z.string().trim().min(2).max(150).optional(),
      description: z.string().trim().max(1000).nullable().optional(),
      unit: z.enum(SERVICE_UNITS).optional(),
      price: z.number().positive().max(9999999999.99).multipleOf(0.01).optional(),
      isActive: z.boolean().optional(),
    }),
  )
  .handler(async ({ data }) => {
    const { supabase } = await requireRole('owner')

    const patch = {}
    if (data.name !== undefined) patch.name = data.name.trim()
    if (data.description !== undefined) {
      patch.description = data.description?.trim() || null
    }
    if (data.unit !== undefined) patch.unit = data.unit
    if (data.price !== undefined) patch.price = roundMoney(data.price)
    if (data.isActive !== undefined) patch.is_active = data.isActive

    const { data: service, error } = await supabase
      .from('services')
      .update(patch)
      .eq('id', data.id)
      .select(serviceColumns)
      .single()

    throwIfError(error, 'Gagal memperbarui layanan')
    return normalizeService(service)
  })

/** Hapus layanan permanen; layanan yang sudah dipakai transaksi harus dinonaktifkan. Owner saja. */
export const deleteService = createServerFn({ method: 'POST' })
  .validator(z.object({ id: z.uuid() }))
  .handler(async ({ data }) => {
    const { supabase } = await requireRole('owner')

    const { data: service, error } = await supabase
      .from('services')
      .delete()
      .eq('id', data.id)
      .select('id, name')
      .maybeSingle()

    if (error) {
      if (error.code === '23503') {
        throw new ApiError(
          'Layanan tidak dapat dihapus karena sudah dipakai pada pesanan. Nonaktifkan layanan agar tidak tersedia untuk pesanan baru.',
          409,
        )
      }
      throwIfError(error, 'Gagal menghapus layanan')
    }

    if (!service) throw new ApiError('Layanan tidak ditemukan.', 404)
    return service
  })
