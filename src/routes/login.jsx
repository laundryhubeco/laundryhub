import { useEffect, useState } from 'react'

import { createFileRoute, Link, useNavigate } from '@tanstack/react-router'
import { AnimatePresence, motion } from 'framer-motion'
import { ArrowLeft, Eye, EyeOff, LockKeyhole, LogIn, Mail, WashingMachine } from 'lucide-react'

import { LoginPreview } from '@/components/login-preview'
import { Button, Field, Input } from '@/components/ui'
import { useAuth } from '@/lib/auth-context'
import { errorMessage } from '@/lib/error-message'
import { easeOutExpo, spring } from '@/lib/motion'
import { useToast } from '@/lib/toast-context'

export const Route = createFileRoute('/login')({
  component: LoginPage,
})

const EMPTY = { email: '', password: '' }

// Selaras dengan validasi server (`z.email()`): wajib ada bagian lokal,
// karakter @, domain, dan titik pada domain.
const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

function LoginPage() {
  const [values, setValues] = useState(EMPTY)
  const [errors, setErrors] = useState({})
  const [submitting, setSubmitting] = useState(false)
  const [showPassword, setShowPassword] = useState(false)
  const { login, profile, isLoading } = useAuth()
  const navigate = useNavigate()
  const toast = useToast()

  useEffect(() => {
    if (!isLoading && profile) navigate({ to: '/app', replace: true })
  }, [isLoading, profile, navigate])

  const update = (key) => (event) => {
    setValues((current) => ({ ...current, [key]: event.target.value }))
    setErrors((current) => ({ ...current, [key]: undefined, form: undefined }))
  }

  const handleSubmit = async (event) => {
    event.preventDefault()
    const nextErrors = {}

    if (!EMAIL_PATTERN.test(values.email.trim())) nextErrors.email = 'Masukkan alamat email yang valid'
    if (values.password.length < 6) nextErrors.password = 'Minimal 6 karakter'

    if (Object.keys(nextErrors).length) {
      setErrors(nextErrors)
      return
    }

    setSubmitting(true)
    try {
      await login({ email: values.email.trim(), password: values.password })
      toast.success('Selamat datang kembali')
      navigate({ to: '/app', replace: true })
    } catch (error) {
      const message = errorMessage(error)
      toast.error(message)
      setErrors({ form: message })
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <main className="min-h-svh bg-canvas lg:grid lg:place-items-center lg:p-8">
      <div className="mx-auto flex min-h-svh w-full max-w-[1200px] flex-col bg-canvas lg:grid lg:min-h-[700px] lg:grid-cols-[minmax(0,46fr)_minmax(0,54fr)] lg:overflow-hidden lg:rounded-[14px] lg:border lg:border-line lg:bg-surface">
        <section className="flex flex-1 flex-col px-5 py-8 sm:px-8 sm:py-10 lg:px-10 lg:py-10 xl:px-14">
          <header>
            <Link
              to="/"
              aria-label="Kembali ke beranda LaundryHub"
              className="inline-flex items-center gap-3 rounded-lg"
            >
              <motion.span
                whileHover={{ rotate: -6, scale: 1.04 }}
                transition={spring}
                className="grid size-10 place-items-center rounded-[10px] bg-brand text-white"
              >
                <WashingMachine aria-hidden="true" className="size-6" />
              </motion.span>
              <span className="text-lg font-bold tracking-[-.02em] text-ink">LaundryHub</span>
            </Link>
          </header>

          <div className="flex flex-1 items-center py-10 lg:py-8">
            <motion.div
              initial={{ y: 10 }}
              animate={{ y: 0 }}
              transition={{ duration: 0.32, ease: easeOutExpo }}
              className="mx-auto w-full max-w-md rounded-[12px] border border-line bg-surface p-5 sm:p-6 lg:max-w-[380px] lg:rounded-none lg:border-0 lg:bg-transparent lg:p-0"
            >
              <h1 className="text-[28px] font-bold leading-9 tracking-[-.03em] text-ink">
                Masuk ke akun Anda
              </h1>
              <p className="mt-2 text-sm leading-6 text-muted sm:text-base">
                Kelola pesanan, status, dan pembayaran dari satu tempat.
              </p>

              <form onSubmit={handleSubmit} className="mt-7 space-y-4" noValidate>
                <Field label="Email" htmlFor="email" required error={errors.email}>
                  <div className="relative">
                    <Mail
                      aria-hidden="true"
                      className="pointer-events-none absolute left-3.5 top-1/2 size-5 -translate-y-1/2 text-muted"
                    />
                    <Input
                      id="email"
                      type="email"
                      autoComplete="username"
                      className="pl-11"
                      value={values.email}
                      onChange={update('email')}
                      placeholder="nama@email.com"
                      error={errors.email}
                      aria-describedby={errors.email ? 'email-error' : undefined}
                    />
                  </div>
                </Field>

                <Field label="Kata sandi" htmlFor="password" required error={errors.password}>
                  <div className="relative">
                    <LockKeyhole
                      aria-hidden="true"
                      className="pointer-events-none absolute left-3.5 top-1/2 size-5 -translate-y-1/2 text-muted"
                    />
                    <Input
                      id="password"
                      type={showPassword ? 'text' : 'password'}
                      autoComplete="current-password"
                      className="pl-11 pr-12"
                      value={values.password}
                      onChange={update('password')}
                      placeholder="••••••••"
                      error={errors.password}
                      aria-describedby={errors.password ? 'password-error' : undefined}
                    />
                    <button
                      type="button"
                      className="absolute right-1 top-1/2 grid size-11 -translate-y-1/2 place-items-center rounded-lg text-muted transition-colors hover:bg-canvas hover:text-ink active:bg-line"
                      aria-label={showPassword ? 'Sembunyikan kata sandi' : 'Tampilkan kata sandi'}
                      aria-pressed={showPassword}
                      onClick={() => setShowPassword((visible) => !visible)}
                    >
                      {showPassword ? (
                        <EyeOff aria-hidden="true" className="size-5" />
                      ) : (
                        <Eye aria-hidden="true" className="size-5" />
                      )}
                    </button>
                  </div>
                </Field>

                <AnimatePresence initial={false}>
                  {errors.form ? (
                    <motion.p
                      key="form-error"
                      role="alert"
                      initial={{ opacity: 0, y: -6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -4 }}
                      transition={{ duration: 0.2 }}
                      className="rounded-lg border border-danger/20 bg-danger-container p-3 text-sm font-semibold text-danger-on-container"
                    >
                      {errors.form}
                    </motion.p>
                  ) : null}
                </AnimatePresence>

                <motion.div whileTap={{ scale: 0.99 }}>
                  <Button type="submit" fullWidth loading={submitting} icon={LogIn}>
                    Masuk
                  </Button>
                </motion.div>
              </form>

              <p className="mt-5 flex items-start gap-2 border-t border-line pt-4 text-sm text-muted">
                <LockKeyhole aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
                Akun pelanggan dibuatkan oleh karyawan di lokasi laundry.
              </p>
            </motion.div>
          </div>

          <footer className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
            <Link
              to="/"
              className="inline-flex min-h-11 items-center gap-1.5 rounded-lg font-semibold transition-colors hover:text-ink"
            >
              <ArrowLeft aria-hidden="true" className="size-3.5" />
              Kembali ke beranda
            </Link>
            <span>© 2026 LaundryHub</span>
          </footer>
        </section>

        <LoginPreview />
      </div>
    </main>
  )
}
