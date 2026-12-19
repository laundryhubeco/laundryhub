/**
 * Pencocokan item navigasi sidebar.
 *
 * - Item `end` hanya aktif pada path persis (mis. `/app`).
 * - Menu Pesanan tetap aktif pada detail order (`/app/orders/:id`), tetapi
 *   tidak pada halaman buat pesanan (`/app/orders/new`) yang punya item sendiri.
 */
export function isNavItemActive(pathname, item) {
  if (item.end) return pathname === item.to || pathname === `${item.to}/`
  if (item.to === '/app/orders') {
    return pathname === '/app/orders' || /^\/app\/orders\/(?!new(?:\/|$))/.test(pathname)
  }
  return pathname === item.to || pathname.startsWith(`${item.to}/`)
}
