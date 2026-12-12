import { useEffect, useRef, useState } from 'react'

import {
  ClipboardList,
  LayoutDashboard,
  Menu,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Shirt,
  User,
  UserCog,
  Users,
  WashingMachine,
  X,
} from 'lucide-react'
import { Link, useNavigate, useRouterState } from '@tanstack/react-router'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'

import { useAuth } from '@/lib/auth-context'
import {
  backdropVariants,
  drawerVariants,
  pageVariants,
  spring,
} from '@/lib/motion'
import { setSidebarCollapsed, useSidebarCollapsed } from '@/lib/sidebar-preference'
import { pauseSmoothScroll, resumeSmoothScroll } from '@/lib/smooth-scroll'
import { Button, IconButton } from '@/components/ui'

const ROLE_LABELS = { owner: 'Owner', employee: 'Karyawan', customer: 'Pelanggan' }

function getInitials(name) {
  return (name ?? 'LH')
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0])
    .join('')
    .toUpperCase()
}

const SIDE_NAV = {
  owner: [
    { to: '/app', label: 'Dashboard', icon: LayoutDashboard, end: true },
    { to: '/app/orders', label: 'Pesanan', icon: ClipboardList },
    { to: '/app/services', label: 'Layanan', icon: Shirt },
    { to: '/app/staff', label: 'Karyawan', icon: UserCog },
    { to: '/app/profile', label: 'Profil', icon: User },
  ],
  employee: [
    { to: '/app', label: 'Beranda', icon: LayoutDashboard, end: true },
    { to: '/app/orders', label: 'Pesanan', icon: ClipboardList },
    { to: '/app/orders/new', label: 'Buat pesanan', icon: Plus },
    { to: '/app/customers', label: 'Pelanggan', icon: Users },
    { to: '/app/profile', label: 'Profil', icon: User },
  ],
  customer: [
    { to: '/app', label: 'Beranda', icon: LayoutDashboard, end: true },
    { to: '/app/orders', label: 'Pesanan saya', icon: ClipboardList },
    { to: '/app/profile', label: 'Profil', icon: User },
  ],
}

function isActive(pathname, item) {
  if (item.end) return pathname === item.to || pathname === `${item.to}/`
  return pathname === item.to || pathname.startsWith(`${item.to}/`)
}

const RAIL_WIDTH = 'w-[68px]'

function NavItem({ item, pathname, scope, rail = false, collapsed = false, onNavigate }) {
  const active = isActive(pathname, item)
  const Icon = item.icon
  const reduceMotion = useReducedMotion()
  // Kolom ikon selebar rel membuat ikon tidak bergeser saat sidebar menyempit.
  const iconColumn = rail ? RAIL_WIDTH : 'w-11'

  return (
    <Link
      to={item.to}
      aria-current={active ? 'page' : undefined}
      onClick={onNavigate}
      title={collapsed ? item.label : undefined}
      className={`relative flex h-11 items-center rounded-r-lg text-sm transition-colors ${
        active
          ? 'bg-brand-container font-bold text-brand-on-container'
          : 'font-semibold text-muted hover:bg-canvas hover:text-ink'
      }`}
    >
      {active ? (
        <motion.span
          layoutId={`sidebar-active-marker-${scope}`}
          aria-hidden="true"
          className="absolute inset-y-1.5 left-0 w-[3px] rounded-r-full bg-brand"
          transition={reduceMotion ? { duration: 0 } : spring}
        />
      ) : null}
      <span className={`grid shrink-0 place-items-center ${iconColumn}`}>
        <Icon aria-hidden="true" className={`size-5 ${active ? 'text-brand' : ''}`} />
      </span>
      <span className={`min-w-0 flex-1 truncate ${collapsed ? '' : 'pr-3'}`}>{item.label}</span>
    </Link>
  )
}

export function AppShell({ children }) {
  const { profile, logout } = useAuth()
  const navigate = useNavigate()
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const menuButtonRef = useRef(null)
  const drawerRef = useRef(null)
  const role = profile?.role ?? 'customer'
  const sideItems = SIDE_NAV[role] ?? SIDE_NAV.customer
  const [lastPathname, setLastPathname] = useState(pathname)
  const collapsed = useSidebarCollapsed()

  // Tutup drawer saat navigasi selesai tanpa memicu render berantai di effect.
  if (lastPathname !== pathname) {
    setLastPathname(pathname)
    setMobileMenuOpen(false)
  }

  useEffect(() => {
    if (!mobileMenuOpen) return undefined

    const trigger = menuButtonRef.current
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    pauseSmoothScroll()

    const getFocusable = () =>
      Array.from(
        drawerRef.current?.querySelectorAll(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ) ?? [],
      )
    const firstFocusable = getFocusable()[0]
    firstFocusable?.focus()

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        setMobileMenuOpen(false)
        return
      }
      if (event.key !== 'Tab') return

      const focusable = getFocusable()
      if (focusable.length === 0) return

      const first = focusable[0]
      const last = focusable[focusable.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      document.body.style.overflow = previousOverflow
      resumeSmoothScroll()
      trigger?.focus()
    }
  }, [mobileMenuOpen])

  const handleLogout = async () => {
    setMobileMenuOpen(false)
    await logout()
    navigate({ to: '/login', replace: true })
  }

  return (
    <div className="min-h-screen bg-canvas">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:bg-brand focus:px-4 focus:py-2 focus:text-white"
      >
        Lewati ke konten utama
      </a>

      {/* Sidebar desktop: menempel di viewport dan bisa menyempit jadi rel ikon. */}
      <aside
        id="app-sidebar"
        data-lenis-prevent
        className={`fixed inset-y-0 left-0 z-40 hidden flex-col overflow-y-auto overflow-x-hidden border-r border-line bg-surface transition-[width] duration-200 ease-[cubic-bezier(0.2,0,0,1)] motion-reduce:transition-none lg:flex ${
          collapsed ? RAIL_WIDTH : 'w-64'
        }`}
      >
        <Link to="/app" className="flex h-16 shrink-0 items-center border-b border-line">
          <span className={`grid shrink-0 place-items-center ${RAIL_WIDTH}`}>
            <span className="grid size-9 place-items-center rounded-lg bg-brand text-white">
              <WashingMachine aria-hidden="true" className="size-5" />
            </span>
          </span>
          <span className={`min-w-0 flex-1 truncate text-lg font-bold leading-tight text-ink ${collapsed ? '' : 'pr-3'}`}>
            LaundryHub
          </span>
        </Link>

        <div className="flex h-16 shrink-0 items-center border-b border-line">
          <span className={`grid shrink-0 place-items-center ${RAIL_WIDTH}`}>
            <span
              title={collapsed ? `${profile?.full_name ?? ''} - ${ROLE_LABELS[role] ?? role}` : undefined}
              className="grid size-9 place-items-center rounded-full bg-brand-container text-sm font-bold text-brand-on-container"
            >
              {getInitials(profile?.full_name)}
            </span>
          </span>
          <span className="min-w-0 flex-1">
            <span className={`block truncate text-sm font-bold text-ink ${collapsed ? '' : 'pr-3'}`}>
              {profile?.full_name}
            </span>
            <span className={`block truncate text-xs text-muted ${collapsed ? '' : 'pr-3'}`}>
              {ROLE_LABELS[role] ?? role}
            </span>
          </span>
        </div>

        <nav aria-label="Navigasi utama" className="flex-1 space-y-1 py-3">
          {sideItems.map((item) => (
            <NavItem
              key={item.to}
              item={item}
              pathname={pathname}
              scope="desktop"
              rail
              collapsed={collapsed}
            />
          ))}
        </nav>

        <div className="shrink-0 border-t border-line py-1">
          <button
            type="button"
            onClick={() => setSidebarCollapsed(!collapsed)}
            aria-expanded={!collapsed}
            aria-controls="app-sidebar"
            title={collapsed ? 'Tampilkan menu' : undefined}
            className="flex h-11 w-full items-center text-sm font-semibold text-muted transition-colors hover:bg-canvas hover:text-ink"
          >
            <span className={`grid shrink-0 place-items-center ${RAIL_WIDTH}`}>
              {collapsed ? (
                <PanelLeftOpen aria-hidden="true" className="size-5" />
              ) : (
                <PanelLeftClose aria-hidden="true" className="size-5" />
              )}
            </span>
            <span className={`min-w-0 flex-1 truncate text-left ${collapsed ? '' : 'pr-3'}`}>
              {collapsed ? 'Tampilkan menu' : 'Sembunyikan menu'}
            </span>
          </button>
          <button
            type="button"
            onClick={handleLogout}
            title={collapsed ? 'Keluar' : undefined}
            className="flex h-11 w-full items-center text-sm font-semibold text-muted transition-colors hover:bg-canvas hover:text-ink"
          >
            <span className={`grid shrink-0 place-items-center ${RAIL_WIDTH}`}>
              <LogOut aria-hidden="true" className="size-5" />
            </span>
            <span className={`min-w-0 flex-1 truncate text-left ${collapsed ? '' : 'pr-3'}`}>Keluar</span>
          </button>
        </div>
      </aside>

      {/* Mobile and tablet top bar */}
      <div
        className={`flex min-h-screen min-w-0 flex-1 flex-col transition-[padding] duration-200 ease-[cubic-bezier(0.2,0,0,1)] motion-reduce:transition-none ${
          collapsed ? 'lg:pl-[68px]' : 'lg:pl-64'
        }`}
      >
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-line bg-surface px-4 py-3 sm:px-6 lg:hidden">
          <Link to="/app" className="flex min-w-0 items-center gap-2">
            <span className="grid size-9 place-items-center rounded-lg bg-brand text-white">
              <WashingMachine aria-hidden="true" className="size-5" />
            </span>
            <span className="truncate text-base font-bold text-ink">LaundryHub</span>
          </Link>
          <div className="flex shrink-0 items-center gap-2">
            <span className="hidden text-xs text-muted sm:inline">{ROLE_LABELS[role] ?? role}</span>
            <span className="grid size-9 place-items-center rounded-full bg-brand-container text-xs font-bold text-brand-on-container">
              {getInitials(profile?.full_name)}
            </span>
            <Button
              ref={menuButtonRef}
              variant="secondary"
              icon={mobileMenuOpen ? X : Menu}
              aria-expanded={mobileMenuOpen}
              aria-controls="mobile-navigation"
              onClick={() => setMobileMenuOpen((open) => !open)}
            >
              Menu
            </Button>
          </div>
        </header>

        <main id="main-content" className="mx-auto w-full max-w-6xl flex-1 px-4 pb-10 pt-5 sm:px-6 sm:pt-8">
          <motion.div
            key={pathname}
            variants={pageVariants}
            initial="initial"
            animate="animate"
          >
            {children}
          </motion.div>
        </main>
      </div>

      <AnimatePresence>
        {mobileMenuOpen ? (
          <>
            <motion.button
              type="button"
              aria-label="Tutup menu"
              variants={backdropVariants}
              initial="hidden"
              animate="show"
              exit="exit"
              className="fixed inset-0 z-40 bg-ink/40 backdrop-blur-[2px] lg:hidden"
              onClick={() => setMobileMenuOpen(false)}
            />
            <motion.aside
              ref={drawerRef}
              id="mobile-navigation"
              role="dialog"
              aria-modal="true"
              aria-label="Navigasi utama"
              variants={drawerVariants}
              initial="hidden"
              animate="show"
              exit="exit"
              className="fixed inset-y-0 left-0 z-50 flex w-[min(20rem,calc(100vw-3rem))] flex-col border-r border-line bg-surface p-4 shadow-overlay lg:hidden"
            >
              <div className="flex items-center justify-between gap-3 border-b border-line pb-4">
                <div className="min-w-0">
                  <p className="truncate font-bold text-ink">{profile?.full_name}</p>
                  <p className="text-sm text-muted">{ROLE_LABELS[role] ?? role}</p>
                </div>
                <IconButton label="Tutup menu" icon={X} onClick={() => setMobileMenuOpen(false)} />
              </div>
              <nav data-lenis-prevent className="mt-4 flex-1 space-y-1 overflow-y-auto" aria-label="Navigasi halaman">
                {sideItems.map((item) => (
                  <NavItem
                    key={item.to}
                    item={item}
                    pathname={pathname}
                    scope="mobile"
                    onNavigate={() => setMobileMenuOpen(false)}
                  />
                ))}
              </nav>
              <Button variant="secondary" fullWidth icon={LogOut} onClick={handleLogout}>
                Keluar
              </Button>
            </motion.aside>
          </>
        ) : null}
      </AnimatePresence>
    </div>
  )
}

export function SignOutButton({ className }) {
  const { logout } = useAuth()
  const navigate = useNavigate()
  return (
    <Button
      className={className}
      variant="secondary"
      icon={LogOut}
      onClick={async () => {
        await logout()
        navigate({ to: '/login', replace: true })
      }}
    >
      Keluar
    </Button>
  )
}
