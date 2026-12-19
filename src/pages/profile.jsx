import { useState } from 'react'

import { useMutation } from '@tanstack/react-query'
import { Eye, EyeOff, KeyRound, Save, User } from 'lucide-react'

import { changeMyPassword, updateMyProfile } from '@/lib/api'
import { useAuth } from '@/lib/auth-context'
import { formatDate } from '@/lib/format'
import { useToast } from '@/lib/toast-context'
import { errorMessage } from '@/lib/error-message'
import { Button, Card, Field, Input, KeyValue, PageHeader, SectionTitle } from '@/components/ui'
import { SignOutButton } from '@/components/sign-out-button'

const ROLE_LABELS = { owner: 'Owner', employee: 'Karyawan', customer: 'Pelanggan' }
const EMPTY_PASSWORD_FORM = {
  currentPassword: '',
  newPassword: '',
  confirmPassword: '',
}

function PasswordField({ id, label, value, onChange, error, autoComplete, hint }) {
  const [show, setShow] = useState(false)
  return (
    <Field label={label} htmlFor={id} required error={error} hint={hint}>
      <div className="relative">
        <Input
          id={id}
          type={show ? 'text' : 'password'}
          value={value}
          onChange={onChange}
          autoComplete={autoComplete}
          className="pr-12"
          error={error}
        />
        <button
          type="button"
          className="absolute right-1 top-1/2 grid size-11 -translate-y-1/2 place-items-center rounded-lg text-muted transition-colors hover:bg-canvas hover:text-ink active:bg-line"
          aria-label={show ? `Sembunyikan ${label.toLowerCase()}` : `Tampilkan ${label.toLowerCase()}`}
          aria-pressed={show}
          onClick={() => setShow((visible) => !visible)}
        >
          {show ? <EyeOff aria-hidden="true" className="size-5" /> : <Eye aria-hidden="true" className="size-5" />}
        </button>
      </div>
    </Field>
  )
}

export function ProfilePage() {
  const { profile, user, refresh } = useAuth()
  const toast = useToast()
  const [form, setForm] = useState({
    fullName: profile?.full_name ?? '',
    phone: profile?.phone ?? '',
  })
  const [nameError, setNameError] = useState('')
  const [dirty, setDirty] = useState(false)
  const [passwordForm, setPasswordForm] = useState(EMPTY_PASSWORD_FORM)
  const [passwordErrors, setPasswordErrors] = useState({})

  // Profil bisa baru tersedia setelah mount (SSR/hidrasi) atau berubah karena
  // refresh. Sinkronkan form hanya selama pengguna belum mengubah isinya.
  const profileName = profile?.full_name ?? ''
  const profilePhone = profile?.phone ?? ''
  if (!dirty && (form.fullName !== profileName || form.phone !== profilePhone)) {
    setForm({ fullName: profileName, phone: profilePhone })
  }

  const mutation = useMutation({
    mutationFn: (payload) => updateMyProfile({ data: payload }),
    onSuccess: async () => {
      setDirty(false)
      await refresh()
      toast.success('Profil diperbarui')
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const passwordMutation = useMutation({
    mutationFn: (payload) => changeMyPassword({ data: payload }),
    onSuccess: () => {
      setPasswordForm(EMPTY_PASSWORD_FORM)
      setPasswordErrors({})
      toast.success('Kata sandi berhasil diperbarui')
    },
    onError: (error) => {
      const message = errorMessage(error)
      setPasswordErrors((current) => ({ ...current, form: message }))
      toast.error(message)
    },
  })

  const submit = (event) => {
    event.preventDefault()
    if (form.fullName.trim().length < 2) {
      setNameError('Nama lengkap minimal 2 karakter.')
      return
    }
    setNameError('')
    mutation.mutate({
      fullName: form.fullName.trim(),
      phone: form.phone.trim() || null,
    })
  }

  const submitPassword = (event) => {
    event.preventDefault()
    const nextErrors = {}
    if (!passwordForm.currentPassword) {
      nextErrors.currentPassword = 'Kata sandi saat ini wajib diisi.'
    }
    if (passwordForm.newPassword.length < 8) {
      nextErrors.newPassword = 'Kata sandi baru minimal 8 karakter.'
    }
    if (passwordForm.newPassword.length > 72) {
      nextErrors.newPassword = 'Kata sandi baru terlalu panjang.'
    }
    if (passwordForm.newPassword && passwordForm.newPassword === passwordForm.currentPassword) {
      nextErrors.newPassword = 'Kata sandi baru harus berbeda dari kata sandi saat ini.'
    }
    if (passwordForm.confirmPassword !== passwordForm.newPassword) {
      nextErrors.confirmPassword = 'Konfirmasi kata sandi tidak cocok.'
    }
    if (Object.keys(nextErrors).length) {
      setPasswordErrors(nextErrors)
      return
    }

    setPasswordErrors({})
    passwordMutation.mutate({
      currentPassword: passwordForm.currentPassword,
      newPassword: passwordForm.newPassword,
      confirmPassword: passwordForm.confirmPassword,
    })
  }

  return (
    <>
      <PageHeader title="Profil" subtitle="Perbarui data kontak dan keamanan akun Anda." />

      <div className="grid gap-6 lg:grid-cols-2">
        <div>
        <Card className="p-5 sm:p-6">
          <SectionTitle>Data diri</SectionTitle>
          <div className="mb-5 flex items-center gap-3 rounded-lg bg-canvas p-3">
            <span className="grid size-12 place-items-center rounded-xl border border-brand/15 bg-brand-container text-brand-on-container">
              <User aria-hidden="true" className="size-6" />
            </span>
            <div className="min-w-0">
              <p className="truncate font-bold text-ink">{profile?.full_name}</p>
              <p className="text-sm font-medium text-muted">{ROLE_LABELS[profile?.role] ?? profile?.role}</p>
            </div>
          </div>

          <form onSubmit={submit} className="space-y-4" noValidate>
            <Field label="Nama lengkap" htmlFor="profile-name" required error={nameError}>
              <Input
                id="profile-name"
                value={form.fullName}
                onChange={(event) => {
                  setForm((current) => ({ ...current, fullName: event.target.value }))
                  setDirty(true)
                  setNameError('')
                }}
              />
            </Field>
            <Field label="Telepon" htmlFor="profile-phone" hint="Opsional">
              <Input
                id="profile-phone"
                type="tel"
                value={form.phone}
                onChange={(event) => {
                  setForm((current) => ({ ...current, phone: event.target.value }))
                  setDirty(true)
                }}
                placeholder="08xxxxxxxxxx"
              />
            </Field>
            <Button type="submit" fullWidth icon={Save} loading={mutation.isPending}>
              Simpan perubahan
            </Button>
          </form>
        </Card>
        </div>

        <div>
        <Card className="p-5 sm:p-6">
          <SectionTitle>Informasi akun</SectionTitle>
          <dl>
            <KeyValue label="Email" value={user?.email ?? 'Belum diisi'} />
            <KeyValue label="Peran" value={ROLE_LABELS[profile?.role] ?? profile?.role} />
            <KeyValue label="Bergabung" value={formatDate(profile?.created_at)} />
            <KeyValue label="ID akun" value={<span className="font-mono text-xs">{profile?.id}</span>} />
          </dl>
          <p className="mt-5 rounded-lg bg-brand-container p-3 text-sm text-brand-on-container">
            Peran akun ditetapkan oleh administrator dan tidak dapat diubah sendiri.
          </p>
        </Card>
        </div>

        <div className="lg:col-span-2">
        <Card className="p-5 sm:p-6">
          <SectionTitle>Ubah kata sandi</SectionTitle>
          <p className="mb-5 max-w-2xl text-sm text-muted">
            Gunakan kata sandi yang kuat dan jangan bagikan ke orang lain. Untuk keamanan, masukkan kata sandi saat ini sebelum menyimpan kata sandi baru.
          </p>

          <form onSubmit={submitPassword} className="max-w-xl space-y-4" noValidate>
            <PasswordField
              id="current-password"
              label="Kata sandi saat ini"
              value={passwordForm.currentPassword}
              onChange={(event) => {
                setPasswordForm((current) => ({ ...current, currentPassword: event.target.value }))
                setPasswordErrors((current) => ({ ...current, currentPassword: undefined, form: undefined }))
              }}
              error={passwordErrors.currentPassword}
              autoComplete="current-password"
            />

            <PasswordField
              id="new-password"
              label="Kata sandi baru"
              value={passwordForm.newPassword}
              onChange={(event) => {
                setPasswordForm((current) => ({ ...current, newPassword: event.target.value }))
                setPasswordErrors((current) => ({ ...current, newPassword: undefined, form: undefined }))
              }}
              error={passwordErrors.newPassword}
              autoComplete="new-password"
              hint="Minimal 8 karakter."
            />

            <PasswordField
              id="confirm-new-password"
              label="Konfirmasi kata sandi baru"
              value={passwordForm.confirmPassword}
              onChange={(event) => {
                setPasswordForm((current) => ({ ...current, confirmPassword: event.target.value }))
                setPasswordErrors((current) => ({ ...current, confirmPassword: undefined, form: undefined }))
              }}
              error={passwordErrors.confirmPassword}
              autoComplete="new-password"
            />

            {passwordErrors.form ? (
              <p role="alert" className="rounded-lg border border-danger/20 bg-danger-container p-3 text-sm font-semibold text-danger-on-container">
                {passwordErrors.form}
              </p>
            ) : null}

            <div className="pt-1">
              <Button type="submit" className="w-full sm:w-auto" icon={KeyRound} loading={passwordMutation.isPending}>
                Perbarui kata sandi
              </Button>
            </div>
          </form>
        </Card>
        </div>
      </div>

      <div className="mt-6 lg:hidden">
        <SignOutButton className="w-full" />
      </div>
    </>
  )
}
