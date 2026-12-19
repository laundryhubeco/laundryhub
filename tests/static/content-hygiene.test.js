import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))

function read(relativePath) {
  return readFileSync(path.join(root, relativePath), 'utf8')
}

test('landing page tidak memakai eyebrow generik di atas heading', () => {
  const landing = read('src/routes/index.jsx')

  assert.doesNotMatch(landing, /Operasional laundry dalam satu alur/)
  assert.doesNotMatch(landing, /Untuk setiap peran/)
  assert.doesNotMatch(landing, /Siap mulai\?/)
  assert.doesNotMatch(landing, /text-sm font-semibold text-brand/)
  assert.doesNotMatch(landing, /Untuk \{content\.label/)
  assert.doesNotMatch(landing, />\s*Pratinjau alur\s*</)
  assert.doesNotMatch(landing, />\s*Contoh alur\s*</)
})

test('landing page memakai teks peran dan langkah yang konkret', () => {
  const landing = read('src/routes/index.jsx')

  assert.match(landing, /Lihat tampilan LaundryHub untuk setiap peran\./)
  assert.match(landing, /Owner melihat ringkasan operasional, karyawan mencatat pesanan dan pembayaran, pelanggan memantau status cucian\./)
  assert.match(landing, /Status pesanan diperbarui/)
  assert.match(landing, /Pembayaran dicatat bertahap/)
  assert.match(landing, /Masuk untuk mengelola pesanan dan pembayaran\./)
  assert.match(landing, /Gunakan akun LaundryHub untuk membuka tampilan sesuai peranmu\./)
})

test('badge status memakai ikon lucide, teks, dan warna tanpa border pill', () => {
  const ui = read('src/components/ui.jsx')
  const badgeBlock = ui.slice(ui.indexOf('export function Badge'), ui.indexOf('const STATUS_TONES'))

  assert.match(badgeBlock, /icon: Icon/)
  assert.match(badgeBlock, /strokeWidth=\{2\.25\}/)
  assert.doesNotMatch(badgeBlock, /\bborder\b/)
  assert.doesNotMatch(badgeBlock, /rounded-full/)

  assert.match(ui, /washing: WashingMachine/)
  assert.match(ui, /drying: Wind/)
  assert.match(ui, /ironing: Shirt/)
})

test('badge dekoratif dan duplikat sudah dibersihkan dari halaman', () => {
  const profile = read('src/pages/profile.jsx')
  const staffList = read('src/pages/staff-list.jsx')
  const orderDetail = read('src/pages/order-detail.jsx')

  assert.doesNotMatch(profile, /\bBadge\b/)
  assert.doesNotMatch(orderDetail, /<Badge[^>]*>\{payment\.referenceNo\}/)
  assert.doesNotMatch(orderDetail, /action=\{<PaymentBadge/)
  assert.match(orderDetail, /Risiko keterlambatan \(Model 3\)/)
  assert.match(orderDetail, /icon=\{FlaskConical\}/)
  assert.match(orderDetail, /high: \{ label: 'Risiko tinggi', tone: 'danger', icon: TriangleAlert \}/)
  assert.doesNotMatch(staffList, /\{count\} akun<\/Badge>/)
  assert.doesNotMatch(staffList, /'Owner' : 'Karyawan'\}<\/Badge>/)
  assert.match(staffList, /icon=\{person\.isActive \? CircleCheck : CircleMinus\}/)
  assert.match(profile, /className="text-sm font-medium text-muted">\{ROLE_LABELS\[profile\?\.role\]/)
})
