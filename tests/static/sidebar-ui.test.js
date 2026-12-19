import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))

function read(relativePath) {
  return readFileSync(path.join(root, relativePath), 'utf8')
}

test('sidebar desktop selalu rail dan membuka overlay saat hover tanpa menggeser konten', () => {
  const shell = read('src/components/app-shell.jsx')

  assert.match(shell, /onPointerEnter=\{handleSidebarPointerEnter\}/)
  assert.match(shell, /onPointerLeave=\{handleSidebarPointerLeave\}/)
  assert.match(shell, /onFocusCapture=\{handleSidebarFocusCapture\}/)
  assert.match(shell, /data-overlay=\{expanded \? 'true' : 'false'\}/)
  assert.match(shell, /expanded \? 'w-52 shadow-overlay' : RAIL_WIDTH/)
  assert.match(shell, /lg:pl-\[68px\]/)
  assert.doesNotMatch(shell, /lg:pl-64/)
})

test('sidebar desktop tidak lagi memakai tombol buka tutup atau preferensi collapse', () => {
  const shell = read('src/components/app-shell.jsx')

  assert.doesNotMatch(shell, /handleToggleSidebar|setSidebarCollapsed|useSidebarCollapsed/)
  assert.doesNotMatch(shell, /aria-controls="app-sidebar"/)
  assert.doesNotMatch(shell, /PanelLeft(Open|Close)/)
})

test('sidebar memakai aksen biru tambahan yang konsisten dengan token', () => {
  const css = read('src/styles.css')
  const shell = read('src/components/app-shell.jsx')

  assert.match(css, /--color-brand-accent: #0284c7/)
  assert.match(css, /--color-brand-accent-container: #e0f2fe/)
  assert.match(css, /--color-brand-accent-on-container: #075985/)
  assert.match(shell, /bg-brand-accent-container\/55/)
  assert.match(shell, /group-hover:bg-brand-accent-container/)
  assert.match(shell, /text-brand-accent-on-container/)
})

test('identitas pengguna desktop berada di footer di atas tombol keluar', () => {
  const shell = read('src/components/app-shell.jsx')
  const aside = shell.slice(shell.indexOf('<aside'), shell.indexOf('</aside>'))

  const navIndex = aside.indexOf('Navigasi utama')
  const userIndex = aside.indexOf('getInitials(profile?.full_name)')
  const logoutIndex = aside.indexOf('onClick={handleLogout}')

  assert.ok(navIndex > 0)
  assert.ok(userIndex > navIndex, 'kartu pengguna harus berada setelah navigasi')
  assert.ok(logoutIndex > userIndex, 'tombol keluar harus berada setelah kartu pengguna')
  assert.match(aside, /transition-\[width,box-shadow\] duration-\[380ms\]/)
  assert.match(shell, /transition-\[opacity,transform\] duration-\[100ms\]/)
})

test('navigasi sidebar memakai activeOptions exact, marker per item, dan ring inset', () => {
  const shell = read('src/components/app-shell.jsx')

  assert.match(shell, /activeOptions=\{\{ exact: true \}\}/)
  assert.doesNotMatch(shell, /layoutId=\{`sidebar-active-marker/)
  assert.match(shell, /focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/)
  assert.match(shell, /transition-\[opacity,transform\] duration-\[240ms\]/)
})

test('mobile tidak lagi memakai hamburger atau drawer', () => {
  const shell = read('src/components/app-shell.jsx')

  assert.doesNotMatch(
    shell,
    /mobileMenuOpen|mobile-navigation|menuButtonRef|drawerRef|drawerVariants|backdropVariants/,
  )
  assert.doesNotMatch(shell, /\bMenu\b/)
  assert.match(shell, /const mobileItems = navGroups\.flatMap\(\(group\) => group\.items\)/)
  assert.match(shell, /<MobileBottomNav items=\{mobileItems\} pathname=\{pathname\} \/>/)
})

test('bottom nav mengapung dengan notch, lingkaran aktif, dan area aman', () => {
  const nav = read('src/components/mobile-bottom-nav.jsx')
  const css = read('src/styles.css')

  assert.match(nav, /data-mobile-bottom-nav/)
  assert.match(nav, /fixed inset-x-0 bottom-0 z-30/)
  assert.match(nav, /pb-\[var\(--mobile-nav-offset\)\]/)
  assert.match(nav, /lg:hidden/)
  assert.match(nav, /aria-label="Navigasi utama"/)
  assert.match(nav, /className="mobile-nav-shadow/)
  assert.match(nav, /style=\{\{ '--nav-x': activeCenter \}\}/)
  assert.match(nav, /size-\[52px\] -translate-y-5/)
  assert.match(nav, /aria-current=\{active \? 'page' : undefined\}/)
  assert.match(nav, /focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/)
  assert.match(nav, /duration-\[320ms\] ease-\[cubic-bezier\(0\.65,0,0\.35,1\)\] motion-reduce:transition-none/)
  assert.match(nav, /shadow-\[var\(--shadow-nav\)\]/)

  assert.match(css, /@property --nav-x/)
  assert.match(css, /--shadow-nav: 0 10px 30px rgba\(15, 23, 42, 0\.1\)/)
  assert.match(css, /--mobile-nav-clearance:/)
  assert.match(css, /mask-image: radial-gradient\(circle 30px at var\(--nav-x\) 6px, transparent 28\.75px, #000 30px\)/)
  assert.match(css, /transition: --nav-x 320ms cubic-bezier\(0\.65, 0, 0\.35, 1\)/)
  assert.match(css, /\.mobile-nav-shadow\s*\{\s*filter: drop-shadow\(var\(--shadow-nav\)\)/)
})

test('bottom nav memakai ikon lucide dan label pendek per role', () => {
  const shell = read('src/components/app-shell.jsx')
  const nav = read('src/components/mobile-bottom-nav.jsx')

  assert.match(shell, /from 'lucide-react'/)
  assert.match(nav, /const Icon = item\.icon/)
  assert.match(nav, /<Icon className="size-5" strokeWidth=\{2\} \/>/)
  assert.match(shell, /to: '\/app\/orders', label: 'Pesanan saya', shortLabel: 'Pesanan'/)
  assert.match(shell, /to: '\/app\/orders\/new', label: 'Buat pesanan', shortLabel: 'Buat'/)

  const ownerBlock = shell.slice(shell.indexOf('owner: ['), shell.indexOf('employee: ['))
  const employeeBlock = shell.slice(shell.indexOf('employee: ['), shell.indexOf('customer: ['))
  const customerBlock = shell.slice(shell.indexOf('customer: ['), shell.indexOf('const RAIL_WIDTH'))

  assert.equal((ownerBlock.match(/\bto:/g) ?? []).length, 5)
  assert.equal((employeeBlock.match(/\bto:/g) ?? []).length, 5)
  assert.equal((customerBlock.match(/\bto:/g) ?? []).length, 3)
})

test('konten mobile dan chatbot menghormati area bottom nav', () => {
  const shell = read('src/components/app-shell.jsx')
  const chatbot = read('src/components/chatbot-widget.jsx')

  assert.match(shell, /pb-\[var\(--mobile-nav-clearance\)\]/)
  assert.match(chatbot, /data-mobile-bottom-nav/)
  assert.match(chatbot, /bottom-\[var\(--mobile-nav-clearance\)\] right-4 sm:right-6 lg:bottom-6 lg:right-6/)
  assert.match(chatbot, /getBottomReserve\(\)/)
  assert.match(chatbot, /bottomLimit - rect\.bottom/)
})

test('tombol keluar mobile ditempatkan di halaman profil', () => {
  const profile = read('src/pages/profile.jsx')
  const shell = read('src/components/app-shell.jsx')
  const signOut = read('src/components/sign-out-button.jsx')

  assert.match(profile, /import \{ SignOutButton \} from '@\/components\/sign-out-button'/)
  assert.match(profile, /<div className="mt-6 lg:hidden">/)
  assert.match(profile, /<SignOutButton className="w-full" \/>/)
  assert.doesNotMatch(shell, /export function SignOutButton/)
  assert.match(signOut, /await logout\(\)/)
  assert.match(signOut, /navigate\(\{ to: '\/login', replace: true \}\)/)
})

test('transisi halaman operasional hanya fade opacity tanpa geser vertikal', () => {
  const motion = read('src/lib/motion.js')
  const pageBlock = motion.slice(
    motion.indexOf('export const pageVariants'),
    motion.indexOf('export const stepVariants'),
  )

  assert.doesNotMatch(pageBlock, /\by:/)
  assert.match(pageBlock, /opacity: 1/)
})
