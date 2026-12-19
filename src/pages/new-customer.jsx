import { useState } from 'react'

import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useNavigate } from '@tanstack/react-router'
import { CheckCircle2, Copy, KeyRound, UserPlus } from 'lucide-react'

import { createCustomerByStaff } from '@/lib/api'
import { useToast } from '@/lib/toast-context'
import { errorMessage } from '@/lib/error-message'
import {
  Button,
  Card,
  Field,
  Input,
  Modal,
  PageHeader,
} from '@/components/ui'

export function NewCustomer() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const toast = useToast()
  const [form, setForm] = useState({ fullName: '', email: '', phone: '' })
  const [errors, setErrors] = useState({})
  const [result, setResult] = useState(null)

  const mutation = useMutation({
    mutationFn: (payload) => createCustomerByStaff({ data: payload }),
    onSuccess: async (data) => {
      setResult(data)
      setForm({ fullName: '', email: '', phone: '' })
      setErrors({})
      await queryClient.invalidateQueries({ queryKey: ['customers'] })
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const submit = (event) => {
    event.preventDefault()
    const nextErrors = {}
    if (form.fullName.trim().length < 2) nextErrors.fullName = 'Masukkan nama minimal 2 karakter.'
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email.trim())) {
      nextErrors.email = 'Masukkan alamat email yang valid.'
    }
    setErrors(nextErrors)
    if (Object.keys(nextErrors).length > 0) return

    mutation.mutate({
      fullName: form.fullName.trim(),
      email: form.email.trim(),
      phone: form.phone.trim() || undefined,
    })
  }

  const copyPassword = async () => {
    try {
      await navigator.clipboard.writeText(result.temporaryPassword)
      toast.success('Kata sandi disalin')
    } catch {
      toast.error('Gagal menyalin, silakan pilih teks secara manual')
    }
  }

  return (
    <>
      <PageHeader
        title="Buat akun pelanggan"
        subtitle="Pelanggan yang belum punya akun bisa dibuatkan di sini."
        showBack
        onBack={() => navigate({ to: '/app/customers' })}
      />

      <div className="mx-auto max-w-xl">
      <Card className="p-5 sm:p-6">
        <form onSubmit={submit} className="space-y-4" noValidate>
          <Field label="Nama lengkap" htmlFor="customer-name" required error={errors.fullName}>
            <Input
              id="customer-name"
              autoComplete="name"
              value={form.fullName}
              onChange={(event) => {
                setForm((current) => ({ ...current, fullName: event.target.value }))
                setErrors((current) => ({ ...current, fullName: undefined }))
              }}
              placeholder="Nama pelanggan"
            />
          </Field>
          <Field label="Email" htmlFor="customer-email" required hint={errors.email ? undefined : 'Email ini dipakai pelanggan untuk masuk.'} error={errors.email}>
            <Input
              id="customer-email"
              type="email"
              autoComplete="email"
              value={form.email}
              onChange={(event) => {
                setForm((current) => ({ ...current, email: event.target.value }))
                setErrors((current) => ({ ...current, email: undefined }))
              }}
              placeholder="nama@email.com"
            />
          </Field>
          <Field label="Telepon" htmlFor="customer-phone" hint="Opsional">
            <Input
              id="customer-phone"
              type="tel"
              autoComplete="tel"
              value={form.phone}
              onChange={(event) => setForm((current) => ({ ...current, phone: event.target.value }))}
              placeholder="08xxxxxxxxxx"
            />
          </Field>

          <div className="rounded-lg bg-brand-container p-3 text-sm text-brand-on-container">
            Kata sandi sementara akan dibuat otomatis dan ditampilkan sekali setelah akun selesai dibuat.
          </div>

          <Button type="submit" fullWidth icon={UserPlus} loading={mutation.isPending}>
            Buat akun
          </Button>
        </form>
      </Card>
      </div>

      <Modal
        open={Boolean(result)}
        onClose={() => {
          setResult(null)
          navigate({ to: '/app/customers' })
        }}
        dismissible={false}
        title="Akun pelanggan berhasil dibuat"
        footer={
          <>
            <Button
              variant="secondary"
              onClick={() => {
                setResult(null)
                navigate({ to: '/app/customers' })
              }}
            >
              Selesai
            </Button>
            <Button
              onClick={() => {
                setResult(null)
                navigate({ to: '/app/orders/new' })
              }}
            >
              Buat pesanan sekarang
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <p className="flex items-start gap-2 text-sm text-success-on-container">
            <CheckCircle2 aria-hidden="true" className="mt-0.5 size-5 shrink-0" />
            Sampaikan kata sandi berikut kepada pelanggan. Kata sandi ini hanya ditampilkan sekali.
          </p>
          <div className="rounded-lg border border-line bg-canvas p-4">
            <p className="text-sm text-muted">Nama</p>
            <p className="font-bold text-ink">{result?.full_name}</p>
            <p className="mt-3 text-sm text-muted">Email</p>
            <p className="font-bold text-ink">{result?.email}</p>
            <p className="mt-3 flex items-center gap-2 text-sm text-muted">
              <KeyRound aria-hidden="true" className="size-4" />
              Kata sandi sementara
            </p>
            <div className="mt-1 flex flex-wrap items-center gap-2">
              <code className="rounded bg-surface px-2 py-1 font-bold text-ink">
                {result?.temporaryPassword}
              </code>
              <Button variant="secondary" icon={Copy} onClick={copyPassword}>
                Salin
              </Button>
            </div>
          </div>
        </div>
      </Modal>
    </>
  )
}
