import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))

function read(relativePath) {
  return readFileSync(path.join(root, relativePath), 'utf8')
}

test('tabel layanan owner tidak memaksa scroll horizontal di layar kecil', () => {
  const page = read('src/pages/services.jsx')

  assert.doesNotMatch(page, /min-w-\[900px\]/)
  assert.match(page, /hidden overflow-hidden rounded-xl border border-line bg-surface xl:block/)
  assert.match(page, /grid gap-3 sm:grid-cols-2 xl:hidden/)
})

test('form layanan owner memvalidasi batas yang sama dengan server', () => {
  const page = read('src/pages/services.jsx')

  assert.match(page, /maxLength=\{SERVICE_LIMITS\.nameMax\}/)
  assert.match(page, /maxLength=\{SERVICE_LIMITS\.descriptionMax\}/)
  assert.match(page, /validateServiceForm\(form\)/)
})

test('halaman karyawan memakai helper jumlah dan total pesanan bersama', () => {
  for (const file of ['src/pages/new-order.jsx', 'src/pages/order-detail.jsx']) {
    const page = read(file)
    assert.match(page, /from '@\/lib\/order-items'/, `${file} harus memakai helper order-items`)
    assert.match(page, /validateOrderItems/, `${file} harus memvalidasi item sebelum menyimpan`)
  }
})

test('katalog customer dan karyawan memakai komponen harga layanan bersama', () => {
  for (const file of [
    'src/pages/customer-home.jsx',
    'src/pages/new-order.jsx',
    'src/pages/order-detail.jsx',
  ]) {
    assert.match(read(file), /ServicePrice/, `${file} harus memakai ServicePrice`)
  }
})

test('layanan memakai tile ikon berwarna per satuan secara konsisten', () => {
  for (const file of [
    'src/pages/services.jsx',
    'src/pages/customer-home.jsx',
    'src/pages/new-order.jsx',
    'src/pages/order-detail.jsx',
  ]) {
    assert.match(read(file), /ServiceUnitTile/, `${file} harus memakai ServiceUnitTile`)
  }

  const shared = read('src/components/service-ui.jsx')
  assert.match(shared, /border-status-washing\/15 bg-status-washing-container text-status-washing-on-container/)
  assert.match(shared, /border-status-ironing\/15 bg-status-ironing-container text-status-ironing-on-container/)
})

test('langkah status memakai token container dan on-container yang kontras', () => {
  const ui = read('src/components/ui.jsx')

  assert.match(ui, /bg-warning-container text-warning-on-container/)
  assert.match(ui, /bg-status-washing-container text-status-washing-on-container/)
  assert.match(ui, /bg-status-ironing-container text-status-ironing-on-container/)
})
