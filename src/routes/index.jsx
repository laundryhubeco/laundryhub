import { useEffect, useRef, useState } from 'react'

import {
  ArrowRight,
  Check,
  CheckCircle2,
  ClipboardList,
  CreditCard,
  Menu,
  PackageCheck,
  WashingMachine,
  X,
} from 'lucide-react'
import { createFileRoute, Link, redirect, useNavigate } from '@tanstack/react-router'
import {
  AnimatePresence,
  motion,
  useReducedMotion,
  useScroll,
  useTransform,
} from 'framer-motion'

import { useAuth } from '@/lib/auth-context'
import { providerCallbackError } from '@/lib/auth-flow-errors'
import { easeOutExpo, heroRise, reveal, stateChange, stagger } from '@/lib/motion'

const ROLE_CONTENT = {
  employee: {
    label: 'Karyawan',
    title: 'Kerja operasional jadi lebih ringan.',
    description: 'Buat pesanan, perbarui status, dan catat pembayaran dari satu alur yang mudah dipindai.',
    action: 'Mulai dari pesanan',
    icon: ClipboardList,
  },
  owner: {
    label: 'Owner',
    title: 'Lihat kondisi laundry dengan cepat.',
    description: 'Pantau pekerjaan, pendapatan, dan layanan yang paling sering dipakai tanpa membuka banyak tempat.',
    action: 'Lihat operasional',
    icon: PackageCheck,
  },
  customer: {
    label: 'Pelanggan',
    title: 'Status cucian selalu jelas.',
    description: 'Lihat proses pengerjaan, estimasi selesai, dan sisa pembayaran tanpa perlu bertanya berulang kali.',
    action: 'Cek pesanan',
    icon: CreditCard,
  },
}

const WORKFLOW = [
  { number: '01', title: 'Pesanan masuk', detail: 'Layanan dan jumlah tercatat dalam satu order.' },
  { number: '02', title: 'Status pesanan diperbarui', detail: 'Status bergerak dari diterima sampai selesai.' },
  { number: '03', title: 'Pembayaran dicatat bertahap', detail: 'Pembayaran bertahap dan sisa tagihan tetap jelas.' },
]

const PREVIEW_STEPS = ['Diterima', 'Dicuci', 'Disetrika', 'Selesai']

export const Route = createFileRoute('/')({
  beforeLoad: ({ location }) => {
    const params = new URLSearchParams(location.searchStr)

    if (params.get('error')) {
      throw redirect({
        to: '/login',
        search: { authError: providerCallbackError(params.get('error')) },
      })
    }

    const code = params.get('code')
    if (code && code.length <= 1024) {
      // Sebagian konfigurasi Supabase mengembalikan ?code= ke Site URL (root)
      // ketika redirectTo tidak cocok. Teruskan ke handler callback agar sesi
      // tetap dapat ditukar tanpa menampilkan landing page kosong.
      throw redirect({ to: '/auth/callback', search: { code } })
    }
  },
  component: Landing,
})

function Landing() {
  const { profile, isLoading } = useAuth()
  const navigate = useNavigate()
  const [activeRole, setActiveRole] = useState('employee')
  const [menuOpen, setMenuOpen] = useState(false)
  const reduceMotion = useReducedMotion()
  const processSectionRef = useRef(null)

  const content = ROLE_CONTENT[activeRole]
  const RoleIcon = content.icon

  const { scrollY } = useScroll()
  const rawPreviewY = useTransform(scrollY, [0, 640], [0, 18])
  const previewY = reduceMotion ? 0 : rawPreviewY

  const { scrollYProgress: processProgress } = useScroll({
    target: processSectionRef,
    offset: ['start 78%', 'end 58%'],
  })
  const processScaleX = reduceMotion ? 1 : processProgress

  useEffect(() => {
    if (!isLoading && profile) navigate({ to: '/app', replace: true })
  }, [isLoading, profile, navigate])

  return (
    <div className="landing-page min-h-screen overflow-x-clip bg-canvas text-ink">
      <motion.header
        initial={reduceMotion ? false : { y: -12, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.5, ease: easeOutExpo }}
        className="sticky top-0 z-50 border-b border-line bg-surface"
      >
        <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-4 sm:px-8 lg:px-10">
          <Link to="/" className="flex items-center gap-3" aria-label="LaundryHub beranda">
            <span className="grid size-9 place-items-center rounded-lg bg-brand text-white">
              <WashingMachine aria-hidden="true" className="size-5" />
            </span>
            <span className="text-lg font-bold tracking-tight">LaundryHub</span>
          </Link>

          <nav className="hidden items-center gap-7 text-sm font-semibold text-muted md:flex" aria-label="Navigasi utama">
            <a href="#untuk-siapa" className="transition-colors hover:text-ink">Untuk siapa</a>
            <a href="#cara-kerja" className="transition-colors hover:text-ink">Cara kerja</a>
            <a href="#mulai" className="transition-colors hover:text-ink">Mulai</a>
          </nav>

          <div className="hidden md:block">
            <Link
              to="/login"
              className="inline-flex min-h-11 items-center gap-2 rounded-[10px] border border-brand-dark/25 bg-brand px-4 text-sm font-semibold text-white transition-colors duration-150 hover:bg-brand-dark"
            >
              Masuk <ArrowRight aria-hidden="true" className="size-4" />
            </Link>
          </div>

          <button
            type="button"
            className="grid size-11 place-items-center rounded-lg border border-control bg-surface text-ink md:hidden"
            aria-label={menuOpen ? 'Tutup menu' : 'Buka menu'}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((open) => !open)}
          >
            {menuOpen ? <X aria-hidden="true" className="size-5" /> : <Menu aria-hidden="true" className="size-5" />}
          </button>
        </div>

        <AnimatePresence initial={false}>
          {menuOpen ? (
            <motion.nav
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={stateChange}
              className="overflow-hidden border-t border-line bg-surface md:hidden"
              aria-label="Menu mobile"
            >
              <div className="mx-auto flex max-w-7xl flex-col gap-1 px-5 py-4 text-sm font-semibold">
                <a href="#untuk-siapa" className="rounded-lg px-3 py-3 hover:bg-canvas" onClick={() => setMenuOpen(false)}>Untuk siapa</a>
                <a href="#cara-kerja" className="rounded-lg px-3 py-3 hover:bg-canvas" onClick={() => setMenuOpen(false)}>Cara kerja</a>
                <a href="#mulai" className="rounded-lg px-3 py-3 hover:bg-canvas" onClick={() => setMenuOpen(false)}>Mulai</a>
                <Link to="/login" className="mt-2 inline-flex min-h-11 items-center justify-center rounded-lg bg-brand px-4 text-white" onClick={() => setMenuOpen(false)}>Masuk ke aplikasi</Link>
              </div>
            </motion.nav>
          ) : null}
        </AnimatePresence>
      </motion.header>

      <main>
        <section className="mx-auto grid max-w-7xl gap-12 px-5 pb-20 pt-12 sm:px-8 sm:pt-16 lg:grid-cols-[1.03fr_.97fr] lg:items-center lg:gap-16 lg:px-10 lg:pb-28 lg:pt-24">
          <motion.div
            variants={stagger(0.08, 0.06)}
            initial={reduceMotion ? false : 'hidden'}
            animate="show"
            className="max-w-2xl"
          >
            <motion.h1
              variants={heroRise}
              className="max-w-3xl text-4xl font-bold leading-[1.08] tracking-[-.04em] text-ink sm:text-5xl lg:text-[4rem]"
            >
              Semua pesanan bergerak dalam satu alur.
            </motion.h1>
            <motion.p variants={heroRise} className="mt-6 max-w-xl text-lg leading-8 text-muted sm:text-xl">
              LaundryHub membantu tim menerima order, memantau proses, dan menjaga pembayaran tetap rapi dari awal sampai selesai.
            </motion.p>
            <motion.div variants={heroRise} className="mt-8 flex flex-col gap-3 sm:flex-row">
              <Link
                to="/login"
                className="inline-flex min-h-12 w-full items-center justify-center gap-2 rounded-[10px] border border-brand-dark/25 bg-brand px-6 text-sm font-bold text-white transition-colors duration-150 hover:bg-brand-dark sm:w-auto"
              >
                Masuk ke aplikasi <ArrowRight aria-hidden="true" className="size-5" />
              </Link>
              <a
                href="#cara-kerja"
                className="inline-flex min-h-12 w-full items-center justify-center rounded-[10px] border border-control bg-surface px-6 text-sm font-bold text-ink transition-colors duration-150 hover:border-brand hover:bg-brand-container hover:text-brand-on-container sm:w-auto"
              >
                Lihat cara kerja
              </a>
            </motion.div>
          </motion.div>

          <motion.div
            initial={reduceMotion ? false : { opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.65, ease: easeOutExpo, delay: 0.1 }}
            style={{ y: previewY }}
            className="mx-auto w-full max-w-xl"
            aria-label="Pratinjau alur LaundryHub"
          >
            <div className="rounded-card border border-line bg-surface p-4 sm:p-5">
              <div className="flex items-center justify-between gap-3 border-b border-line pb-4">
                <p className="text-lg font-bold tracking-tight text-ink">Alur kerja laundry</p>
                <span className="grid size-10 place-items-center rounded-lg border border-brand/15 bg-brand-container text-brand-on-container">
                  <ClipboardList aria-hidden="true" className="size-5" />
                </span>
              </div>
              <div className="grid gap-3 py-4 sm:grid-cols-3">
                <PreviewMetric label="Pesanan" value="Aktif" icon={PackageCheck} />
                <PreviewMetric label="Status" value="Terpantau" icon={ClipboardList} />
                <PreviewMetric label="Bayar" value="Tercatat" icon={CreditCard} />
              </div>
              <div className="rounded-lg border border-line bg-canvas p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <p className="font-bold text-ink">Order berjalan dengan jelas</p>
                  <span className="inline-flex items-center gap-1 rounded-[5px] bg-success-container px-1.5 py-0.5 text-[11px] font-semibold leading-4 text-success-on-container">
                    <CheckCircle2 aria-hidden="true" strokeWidth={2.25} className="size-3.5 shrink-0" />
                    Berjalan
                  </span>
                </div>
                <div className="relative mt-5 grid grid-cols-4 gap-2">
                  <span aria-hidden="true" className="absolute left-[12%] right-[12%] top-4 h-px bg-line" />
                  <motion.span
                    aria-hidden="true"
                    className="absolute left-[12%] right-[50%] top-4 h-px origin-left bg-brand"
                    initial={reduceMotion ? false : { scaleX: 0 }}
                    animate={{ scaleX: 1 }}
                    transition={{ duration: 0.6, ease: easeOutExpo, delay: 0.35 }}
                  />
                  {PREVIEW_STEPS.map((step, index) => (
                    <div key={step} className="relative text-center">
                      <span
                        className={`mx-auto grid size-8 place-items-center rounded-full border text-xs font-bold ${
                          index < 2
                            ? 'border-brand bg-brand text-white'
                            : 'border-line bg-surface text-muted'
                        }`}
                      >
                        {index < 2 ? <Check aria-hidden="true" className="size-4" /> : index + 1}
                      </span>
                      <p className={`mt-2 text-[11px] font-semibold leading-4 ${index < 2 ? 'text-ink' : 'text-muted'}`}>{step}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </motion.div>
        </section>

        <section id="untuk-siapa" className="border-y border-line bg-surface">
          <div className="mx-auto max-w-7xl px-5 py-16 sm:px-8 lg:px-10 lg:py-20">
            <div className="grid gap-10 lg:grid-cols-[.75fr_1.25fr] lg:items-start">
              <motion.div
                variants={reveal}
                initial={reduceMotion ? false : 'hidden'}
                whileInView="show"
                viewport={{ once: true, margin: '-80px' }}
              >
                <h2 className="max-w-md text-3xl font-bold leading-tight tracking-[-.03em] sm:text-4xl">Lihat tampilan LaundryHub untuk setiap peran.</h2>
                <p className="mt-4 max-w-md leading-7 text-muted">Owner melihat ringkasan operasional, karyawan mencatat pesanan dan pembayaran, pelanggan memantau status cucian.</p>
              </motion.div>
              <div>
                <div className="flex gap-2 overflow-x-auto pb-2" role="tablist" aria-label="Peran pengguna">
                  {Object.entries(ROLE_CONTENT).map(([role, item]) => {
                    const active = activeRole === role
                    return (
                      <button
                        key={role}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        className={`relative min-h-11 shrink-0 rounded-lg px-4 text-sm font-bold transition-colors ${
                          active
                            ? 'text-white'
                            : 'border border-line bg-canvas text-muted hover:border-control hover:text-ink'
                        }`}
                        onClick={() => setActiveRole(role)}
                      >
                        {active ? (
                          <motion.span
                            layoutId="landing-role-tab"
                            className="absolute inset-0 rounded-lg bg-ink"
                            transition={reduceMotion ? { duration: 0 } : stateChange}
                          />
                        ) : null}
                        <span className="relative z-10">{item.label}</span>
                      </button>
                    )
                  })}
                </div>

                <AnimatePresence mode="wait" initial={false}>
                  <motion.div
                    key={activeRole}
                    initial={reduceMotion ? false : { opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={reduceMotion ? { opacity: 0 } : { opacity: 0, y: -6 }}
                    transition={stateChange}
                    className="mt-4 grid gap-6 rounded-card border border-line bg-surface p-6 sm:grid-cols-[auto_1fr] sm:items-start sm:p-8"
                    role="tabpanel"
                  >
                    <span className="grid size-12 place-items-center rounded-xl border border-brand/15 bg-brand-container text-brand-on-container">
                      <RoleIcon aria-hidden="true" className="size-6" />
                    </span>
                    <div>
                      <h3 className="text-2xl font-bold tracking-tight text-ink">{content.title}</h3>
                      <p className="mt-3 max-w-xl leading-7 text-muted">{content.description}</p>
                      <Link to="/login" className="mt-6 inline-flex min-h-11 items-center gap-2 rounded-lg px-1 text-sm font-bold text-brand transition-colors hover:text-brand-dark">
                        {content.action} <ArrowRight aria-hidden="true" className="size-4" />
                      </Link>
                    </div>
                  </motion.div>
                </AnimatePresence>
              </div>
            </div>
          </div>
        </section>

        <section id="cara-kerja" ref={processSectionRef} className="mx-auto max-w-7xl px-5 py-16 sm:px-8 lg:px-10 lg:py-24">
          <motion.div
            variants={reveal}
            initial={reduceMotion ? false : 'hidden'}
            whileInView="show"
            viewport={{ once: true, margin: '-80px' }}
            className="flex flex-col justify-between gap-5 sm:flex-row sm:items-end"
          >
            <div>
              <h2 className="max-w-xl text-3xl font-bold leading-tight tracking-[-.03em] sm:text-4xl">Dari pakaian diterima sampai siap diambil.</h2>
            </div>
          </motion.div>

          <div className="relative mt-10 hidden h-px bg-line md:block" aria-hidden="true">
            <motion.span
              style={{ scaleX: processScaleX }}
              className="absolute inset-0 origin-left bg-brand"
            />
          </div>

          <motion.div
            variants={stagger(0.08)}
            initial={reduceMotion ? false : 'hidden'}
            whileInView="show"
            viewport={{ once: true, margin: '-60px' }}
            className="mt-6 grid gap-4 md:mt-8 md:grid-cols-3"
          >
            {WORKFLOW.map((item) => (
              <motion.article
                key={item.number}
                variants={reveal}
                className="rounded-card border border-line bg-surface p-6"
              >
                <span className="grid size-10 place-items-center rounded-lg border border-brand/15 bg-brand-container text-sm font-bold text-brand-on-container">
                  {item.number}
                </span>
                <h3 className="mt-6 text-xl font-bold tracking-tight text-ink">{item.title}</h3>
                <p className="mt-3 leading-7 text-muted">{item.detail}</p>
              </motion.article>
            ))}
          </motion.div>
        </section>

        <section id="mulai" className="mx-auto max-w-7xl px-5 pb-16 sm:px-8 lg:px-10 lg:pb-24">
          <motion.div
            variants={reveal}
            initial={reduceMotion ? false : 'hidden'}
            whileInView="show"
            viewport={{ once: true, margin: '-80px' }}
            className="rounded-card border border-line bg-surface px-6 py-10 sm:px-10 sm:py-14 lg:px-16"
          >
            <div className="max-w-2xl">
              <h2 className="text-3xl font-bold leading-tight tracking-[-.03em] text-ink sm:text-4xl">Masuk untuk mengelola pesanan dan pembayaran.</h2>
              <p className="mt-4 max-w-xl leading-7 text-muted">Gunakan akun LaundryHub untuk membuka tampilan sesuai peranmu.</p>
              <div className="mt-7">
                <Link
                  to="/login"
                  className="inline-flex min-h-12 items-center gap-2 rounded-[10px] border border-brand-dark/25 bg-brand px-6 text-sm font-bold text-white transition-colors duration-150 hover:bg-brand-dark"
                >
                  Masuk ke aplikasi <ArrowRight aria-hidden="true" className="size-5" />
                </Link>
              </div>
            </div>
          </motion.div>
        </section>
      </main>

      <footer className="border-t border-line bg-surface">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-5 py-6 text-sm text-muted sm:flex-row sm:items-center sm:justify-between sm:px-8 lg:px-10">
          <p className="font-semibold text-ink">LaundryHub</p>
          <p>Klinik Laundry</p>
        </div>
      </footer>
    </div>
  )
}

function PreviewMetric({ label, value, icon: Icon }) {
  return (
    <div className="rounded-lg border border-line bg-canvas p-3">
      <span className="grid size-8 place-items-center rounded-lg border border-brand/15 bg-brand-container text-brand-on-container">
        <Icon aria-hidden="true" className="size-4" />
      </span>
      <p className="mt-3 text-xs font-semibold text-muted">{label}</p>
      <p className="mt-0.5 text-sm font-bold text-ink">{value}</p>
    </div>
  )
}
