import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))

function read(relativePath) {
  return readFileSync(path.join(root, relativePath), 'utf8')
}

const migration0021 = 'drizzle/0021_grant_owner_service_delete.sql'

test('migration 0021 tersedia dan terdaftar di journal', () => {
  assert.equal(existsSync(path.join(root, migration0021)), true)
  const journal = JSON.parse(read('drizzle/meta/_journal.json'))
  const tags = journal.entries.map((entry) => entry.tag)
  assert.ok(tags.includes('0021_grant_owner_service_delete'))
})

test('delete layanan hanya owner dan menghormati foreign key order_items', () => {
  const sql = read(migration0021)
  const services = read('src/lib/api/services.server-fns.js')

  assert.match(sql, /GRANT DELETE ON TABLE public\.services TO authenticated/)
  assert.match(sql, /USING \(public\.current_user_role\(\) IS NOT DISTINCT FROM 'owner'\)/)
  assert.match(services, /export const deleteService/)
  assert.match(services, /deleteService[\s\S]*requireRole\('owner'\)/)
  assert.match(services, /error\.code === '23503'/)
  assert.match(services, /Nonaktifkan layanan/)
})

test('hapus akun karyawan hanya owner, menolak owner, dan memeriksa riwayat transaksi', () => {
  const auth = read('src/lib/api/auth.server-fns.js')
  const start = auth.indexOf('export const deleteEmployeeByOwner')
  const block = auth.slice(start, auth.indexOf('export const signOut', start))

  assert.ok(start > 0, 'deleteEmployeeByOwner harus tersedia')
  assert.match(block, /requireRole\('owner'\)/)
  assert.match(block, /data\.id === user\.id/)
  assert.match(block, /profile\.role !== 'employee'/)
  assert.match(block, /from\('orders'\)/)
  assert.match(block, /from\('payments'\)/)
  assert.match(block, /from\('order_status_history'\)/)
  assert.match(block, /admin\.auth\.admin\.deleteUser\(data\.id\)/)
})

test('UI layanan dan karyawan memakai konfirmasi hapus dengan varian danger', () => {
  const ui = read('src/components/ui.jsx')
  const services = read('src/pages/services.jsx')
  const staffList = read('src/pages/staff-list.jsx')

  assert.match(ui, /dangerGhost:/)
  assert.match(services, /import \{ createService, deleteService, listAllServices, updateService \}/)
  assert.match(services, /title="Hapus layanan"/)
  assert.match(services, /variant="danger"[\s\S]*Hapus layanan/)
  assert.match(services, /onClick=\{\(\) => setDeleting\(service\)\}/)

  assert.match(staffList, /import \{ createEmployeeByOwner, deleteEmployeeByOwner, listStaff \}/)
  assert.match(staffList, /title="Hapus akun karyawan"/)
  assert.match(staffList, /variant="danger"[\s\S]*Hapus akun/)
  assert.match(staffList, /<StaffSection title="Pemilik" count=\{filteredOwners\.length\} people=\{filteredOwners\} \/>/)
  assert.match(staffList, /onDelete=\{setDeleting\}/)
})
