import { useRef, useState, useSyncExternalStore } from 'react'

import {
  ClipboardList,
  LayoutDashboard,
  LogOut,
  Plus,
  Shirt,
  User,
  UserCog,
  Users,
  WashingMachine,
} from 'lucide-react'
import { Link, useNavigate, useRouterState } from '@tanstack/react-router'
import { motion, useReducedMotion } from 'framer-motion'

import { useAuth } from '@/lib/auth-context'
import { easeState, pageVariants } from '@/lib/motion'
import { isNavItemActive } from '@/lib/sidebar-active'
import { ChatbotWidget } from '@/components/chatbot-widget'
import { MobileBottomNav } from '@/components/mobile-bottom-nav'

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
    {
      label: 'Operasional',
      items: [
        { to: '/app', label: 'Dashboard', icon: LayoutDashboard, end: true },
        { to: '/app/orders', label: 'Pesanan', icon: ClipboardList },
        { to: '/app/services', label: 'Layanan', icon: Shirt },
        { to: '/app/staff', label: 'Karyawan', icon: UserCog },
      ],
    },
    {
      label: 'Akun',
      items: [{ to: '/app/profile', label: 'Profil', icon: User }],
    },
  ],
  employee: [
    {
      label: 'Operasional',
      items: [
        { to: '/app', label: 'Beranda', icon: LayoutDashboard, end: true },
        { to: '/app/orders', label: 'Pesanan', icon: ClipboardList },
        { to: '/app/orders/new', label: 'Buat pesanan', shortLabel: 'Buat', icon: Plus },
        { to: '/app/customers', label: 'Pelanggan', icon: Users },
      ],
    },
    {
      label: 'Akun',
      items: [{ to: '/app/profile', label: 'Profil', icon: User }],
    },
  ],
  customer: [
    {
      label: 'Aktivitas',
      items: [
        { to: '/app', label: 'Beranda', icon: LayoutDashboard, end: true },
        { to: '/app/orders', label: 'Pesanan saya', shortLabel: 'Pesanan', icon: ClipboardList },
      ],
    },
    {
      label: 'Akun',
      items: [{ to: '/app/profile', label: 'Profil', icon: User }],
    },
  ],
}

const RAIL_WIDTH = 'w-[68px]'

function subscribeHydration() {
  return () => {}
}

function useHydrated() {
  return useSyncExternalStore(
    subscribeHydration,
    () => true,
    () => false,
  )
}

function visibilityClass(expanded, ready, extra = '') {
  return [
    'min-w-0 overflow-hidden whitespace-nowrap',
    expanded ? 'translate-x-0 opacity-100' : '-translate-x-1.5 opacity-0',
    ready
      ? expanded
        ? 'transition-[opacity,transform] duration-[240ms] delay-[140ms] ease-[cubic-bezier(0.65,0,0.35,1)] motion-reduce:transition-none motion-reduce:delay-0'
        : 'transition-[opacity,transform] duration-[100ms] delay-0 ease-out motion-reduce:transition-none'
      : '',
    extra,
  ]
    .filter(Boolean)
    .join(' ')
}

function NavItem({ item, pathname, scope, expanded = true, ready = true }) {
  const active = isNavItemActive(pathname, item)
  const Icon = item.icon
  const reduceMotion = useReducedMotion()

  const marker = active ? (
    <motion.span
      aria-hidden="true"
      className="absolute inset-y-2 left-0 w-[3px] rounded-r-full bg-brand"
      initial={reduceMotion ? { opacity: 1 } : { opacity: 0, scaleY: 0.55 }}
      animate={{ opacity: 1, scaleY: 1 }}
      transition={reduceMotion ? { duration: 0 } : { duration: 0.16, ease: easeState }}
    />
  ) : null

  const iconTile = (
    <span
      className={`grid size-8 place-items-center rounded-lg transition-[background-color,color] duration-150 ease-out ${
        active
          ? 'bg-brand text-white'
          : 'group-hover:bg-brand-accent-container group-hover:text-brand-accent-on-container'
      }`}
    >
      <Icon aria-hidden="true" className="size-[18px]" />
    </span>
  )

  return (
    <Link
      to={item.to}
      activeOptions={{ exact: true }}
      aria-current={active ? 'page' : undefined}
      data-nav-scope={scope}
      className={`group relative flex h-11 items-center overflow-hidden rounded-r-xl text-sm transition-[background-color,color] duration-150 ease-out focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand ${
        active
          ? 'bg-brand-container font-bold text-brand-on-container'
          : 'font-semibold text-muted hover:bg-canvas hover:text-ink active:bg-surface-subtle'
      }`}
    >
      {marker}
      <span className="grid w-[68px] shrink-0 place-items-center">{iconTile}</span>
      <span className={`flex-1 pr-3 ${visibilityClass(expanded, ready)}`}>{item.label}</span>
    </Link>
  )
}

export function AppShell({ children }) {
  const { profile, logout } = useAuth()
  const navigate = useNavigate()
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const sidebarRef = useRef(null)
  const role = profile?.role ?? 'customer'
  const navGroups = SIDE_NAV[role] ?? SIDE_NAV.customer
  const mobileItems = navGroups.flatMap((group) => group.items)
  const [lastPathname, setLastPathname] = useState(pathname)
  const ready = useHydrated()
  const [hoverOpen, setHoverOpen] = useState(false)
  const [focusOpen, setFocusOpen] = useState(false)
  const suppressHoverRef = useRef(false)
  const suppressFocusRef = useRef(false)

  // Tutup overlay saat navigasi selesai tanpa memicu render berantai di effect.
  if (lastPathname !== pathname) {
    setLastPathname(pathname)
    setHoverOpen(false)
    setFocusOpen(false)
  }

  function handleSidebarPointerEnter(event) {
    if (event.pointerType && event.pointerType !== 'mouse') return
    if (suppressHoverRef.current) return
    setHoverOpen(true)
  }

  function handleSidebarPointerLeave(event) {
    if (event.pointerType && event.pointerType !== 'mouse') return
    suppressHoverRef.current = false
    setHoverOpen(false)
  }

  function handleSidebarFocusCapture() {
    if (suppressFocusRef.current) return
    setFocusOpen(true)
  }

  function handleSidebarBlurCapture(event) {
    if (event.relatedTarget && event.currentTarget.contains(event.relatedTarget)) return
    suppressFocusRef.current = false
    setFocusOpen(false)
  }

  function handleSidebarKeyDown(event) {
    if (event.key !== 'Escape' || !(hoverOpen || focusOpen)) return
    suppressHoverRef.current = true
    suppressFocusRef.current = true
    setHoverOpen(false)
    setFocusOpen(false)
  }

  const handleLogout = async () => {
    setHoverOpen(false)
    setFocusOpen(false)
    await logout()
    navigate({ to: '/login', replace: true })
  }

  const expanded = hoverOpen || focusOpen

  return (
    <div className="min-h-screen bg-canvas">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:bg-brand focus:px-4 focus:py-2 focus:text-white"
      >
        Lewati ke konten utama
      </a>

      {/* Sidebar desktop: selalu rail, hover/fokus membuka overlay tanpa menggeser konten. */}
      <aside
        id="app-sidebar"
        ref={sidebarRef}
        data-open={expanded ? 'true' : 'false'}
        data-overlay={expanded ? 'true' : 'false'}
        data-lenis-prevent
        onPointerEnter={handleSidebarPointerEnter}
        onPointerLeave={handleSidebarPointerLeave}
        onFocusCapture={handleSidebarFocusCapture}
        onBlurCapture={handleSidebarBlurCapture}
        onKeyDown={handleSidebarKeyDown}
        className={`fixed inset-y-0 left-0 z-40 hidden flex-col overflow-y-auto overflow-x-hidden border-r border-line bg-surface lg:flex ${
          ready
            ? expanded
              ? 'transition-[width,box-shadow] duration-[380ms] ease-[cubic-bezier(0.65,0,0.35,1)] motion-reduce:transition-none'
              : 'transition-[width,box-shadow] duration-[300ms] delay-[100ms] ease-[cubic-bezier(0.4,0,0.2,1)] motion-reduce:transition-none motion-reduce:delay-0'
            : ''
        } ${expanded ? 'w-52 shadow-overlay' : RAIL_WIDTH}`}
      >
        <Link
          to="/app"
          className="flex h-16 shrink-0 items-center border-b border-line focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand"
        >
          <span className="grid w-[68px] shrink-0 place-items-center">
            <span className="grid size-9 place-items-center rounded-xl bg-brand text-white">
              <WashingMachine aria-hidden="true" className="size-5" />
            </span>
          </span>
          <span className={`flex min-w-0 flex-1 flex-col ${visibilityClass(expanded, ready)}`}>
            <span className="truncate text-base font-bold leading-tight text-ink">
              LaundryHub
            </span>
            <span className="truncate text-[11px] font-semibold leading-tight text-brand-accent-on-container">
              Klinik Laundry
            </span>
          </span>
        </Link>

        <nav aria-label="Navigasi utama" className="flex-1 py-1">
          {navGroups.map((group, groupIndex) => (
            <div key={group.label} className="mb-1">
              <p
                aria-hidden={expanded ? undefined : 'true'}
                className={`px-4 pb-1 pt-3 text-[11px] font-semibold leading-4 text-brand-accent-on-container ${visibilityClass(expanded, ready)}`}
              >
                <span
                  aria-hidden="true"
                  className="mr-1.5 inline-block size-1.5 rounded-full bg-brand-accent align-middle"
                />
                {group.label}
              </p>
              <div className="space-y-1">
                {group.items.map((item) => (
                  <NavItem
                    key={item.to}
                    item={item}
                    pathname={pathname}
                    scope={`desktop-${groupIndex}`}
                    expanded={expanded}
                    ready={ready}
                  />
                ))}
              </div>
            </div>
          ))}
        </nav>

        <div className="mt-auto shrink-0 border-t border-line p-2">
          <div className="mb-1 flex items-center overflow-hidden rounded-xl bg-brand-accent-container/55 p-2 ring-1 ring-inset ring-brand-accent/20">
            <span className="grid size-9 shrink-0 place-items-center rounded-lg border border-brand-accent/25 bg-surface text-sm font-bold text-brand-accent-on-container">
              {getInitials(profile?.full_name)}
            </span>
            <span className={`ml-3 min-w-0 flex-1 ${visibilityClass(expanded, ready)}`}>
              <span className="block truncate text-sm font-bold leading-tight text-ink">
                {profile?.full_name}
              </span>
              <span className="block truncate text-xs font-medium leading-tight text-brand-accent-on-container">
                {ROLE_LABELS[role] ?? role}
              </span>
            </span>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="group flex h-11 w-full items-center rounded-xl text-sm font-semibold text-muted transition-[background-color,color] duration-150 ease-out hover:bg-danger-container/60 hover:text-danger-on-container focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-danger"
          >
            <span className="grid w-[52px] shrink-0 place-items-center">
              <span className="grid size-8 place-items-center rounded-lg transition-[background-color,color] duration-150 ease-out group-hover:bg-danger-container group-hover:text-danger">
                <LogOut aria-hidden="true" className="size-[18px]" />
              </span>
            </span>
            <span className={`flex-1 pr-2 text-left ${visibilityClass(expanded, ready)}`}>Keluar</span>
          </button>
        </div>
      </aside>

      {/* Mobile and tablet: header ringkas tanpa hamburger, navigasi pindah ke bottom nav. */}
      <div className="flex min-h-screen min-w-0 flex-1 flex-col lg:pl-[68px]">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-line bg-surface px-4 py-3 sm:px-6 lg:hidden">
          <Link to="/app" className="flex min-w-0 items-center gap-2">
            <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-brand text-white">
              <WashingMachine aria-hidden="true" className="size-5" />
            </span>
            <span className="truncate text-base font-bold text-ink">LaundryHub</span>
          </Link>
          <div className="flex shrink-0 items-center gap-2">
            <span className="hidden text-xs text-muted sm:inline">{ROLE_LABELS[role] ?? role}</span>
            <span
              aria-hidden="true"
              className="grid size-9 place-items-center rounded-lg border border-brand-accent/25 bg-brand-accent-container text-xs font-bold text-brand-accent-on-container"
            >
              {getInitials(profile?.full_name)}
            </span>
          </div>
        </header>

        <main
          id="main-content"
          className="mx-auto w-full max-w-6xl flex-1 px-4 pb-[var(--mobile-nav-clearance)] pt-5 sm:px-6 sm:pt-8 lg:pb-10"
        >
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

      <MobileBottomNav items={mobileItems} pathname={pathname} />

      {role === 'customer' || role === 'employee' ? (
        <ChatbotWidget role={role} />
      ) : null}
    </div>
  )
}
