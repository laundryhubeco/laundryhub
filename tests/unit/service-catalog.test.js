import test from 'node:test'
import assert from 'node:assert/strict'

import {
  filterServices,
  serviceStatusCounts,
  SERVICE_LIMITS,
  validateServiceForm,
} from '../../src/lib/service-catalog.js'

const VALID_FORM = {
  name: '  Cuci Setrika Kiloan  ',
  description: '  Layanan kiloan standar  ',
  unit: 'kg',
  price: '8000',
  isActive: true,
}

test('validateServiceForm menormalkan data yang valid', () => {
  const result = validateServiceForm(VALID_FORM)

  assert.equal(result.valid, true)
  assert.deepEqual(result.errors, {})
  assert.deepEqual(result.data, {
    name: 'Cuci Setrika Kiloan',
    description: 'Layanan kiloan standar',
    unit: 'kg',
    price: 8000,
    isActive: true,
  })
})

test('validateServiceForm mengosongkan keterangan opsional menjadi null', () => {
  const result = validateServiceForm({ ...VALID_FORM, description: '   ', isActive: false })

  assert.equal(result.valid, true)
  assert.equal(result.data.description, null)
  assert.equal(result.data.isActive, false)
})

test('validateServiceForm menolak nama di luar batas', () => {
  const tooShort = validateServiceForm({ ...VALID_FORM, name: 'A' })
  assert.equal(tooShort.valid, false)
  assert.match(tooShort.errors.name, /minimal 2 karakter/i)

  const tooLong = validateServiceForm({
    ...VALID_FORM,
    name: 'a'.repeat(SERVICE_LIMITS.nameMax + 1),
  })
  assert.equal(tooLong.valid, false)
  assert.match(tooLong.errors.name, /maksimal 150 karakter/i)
})

test('validateServiceForm menolak keterangan melebihi 1.000 karakter', () => {
  const result = validateServiceForm({
    ...VALID_FORM,
    description: 'a'.repeat(SERVICE_LIMITS.descriptionMax + 1),
  })

  assert.equal(result.valid, false)
  assert.match(result.errors.description, /maksimal 1\.000 karakter/i)
})

test('validateServiceForm menolak satuan yang tidak tersedia', () => {
  const result = validateServiceForm({ ...VALID_FORM, unit: 'liter' })

  assert.equal(result.valid, false)
  assert.match(result.errors.unit, /satuan yang tersedia/i)
})

test('validateServiceForm menolak harga kosong, nol, negatif, dan bukan angka', () => {
  for (const price of ['', '0', '0.00', '-5000', 'abc', '7.000']) {
    const result = validateServiceForm({ ...VALID_FORM, price })
    assert.equal(result.valid, false, `harga ${JSON.stringify(price)} harus ditolak`)
    assert.ok(result.errors.price)
  }
})

test('validateServiceForm menolak harga dengan lebih dari dua desimal', () => {
  const result = validateServiceForm({ ...VALID_FORM, price: '7000.999' })

  assert.equal(result.valid, false)
  assert.match(result.errors.price, /2 angka desimal/i)
})

test('validateServiceForm menerima batas harga maksimum dan menolak di atasnya', () => {
  const max = validateServiceForm({ ...VALID_FORM, price: String(SERVICE_LIMITS.priceMax) })
  assert.equal(max.valid, true)
  assert.equal(max.data.price, SERVICE_LIMITS.priceMax)

  const above = validateServiceForm({ ...VALID_FORM, price: '10000000000' })
  assert.equal(above.valid, false)
  assert.match(above.errors.price, /melebihi batas maksimal/i)

  const huge = validateServiceForm({ ...VALID_FORM, price: '9'.repeat(400) })
  assert.equal(huge.valid, false)
  assert.match(huge.errors.price, /melebihi batas maksimal/i)
})

test('validateServiceForm menerima harga desimal dengan satu atau dua angka', () => {
  assert.equal(validateServiceForm({ ...VALID_FORM, price: '15000.5' }).data.price, 15000.5)
  assert.equal(validateServiceForm({ ...VALID_FORM, price: '15000.50' }).data.price, 15000.5)
})

test('serviceStatusCounts menghitung semua status', () => {
  const counts = serviceStatusCounts([
    { isActive: true },
    { isActive: false },
    { isActive: true },
  ])

  assert.deepEqual(counts, { all: 3, active: 2, inactive: 1 })
})

test('filterServices mencari nama, keterangan, dan satuan tanpa peka huruf besar', () => {
  const services = [
    { id: '1', name: 'Cuci Sepatu', description: 'Per pasang', unit: 'pasang', isActive: true },
    { id: '2', name: 'Bed Cover', description: 'Satuan besar', unit: 'pcs', isActive: true },
    { id: '3', name: 'Setrika Saja', description: 'Kiloan', unit: 'kg', isActive: true },
  ]

  assert.deepEqual(
    filterServices(services, { query: 'SEPATU' }).map((service) => service.id),
    ['1'],
  )
  assert.deepEqual(
    filterServices(services, { query: 'pcs' }).map((service) => service.id),
    ['2'],
  )
  assert.deepEqual(
    filterServices(services, { query: 'kiloan' }).map((service) => service.id),
    ['3'],
  )
})

test('filterServices mengurutkan layanan aktif lebih dulu lalu nama', () => {
  const services = [
    { id: '1', name: 'Setrika Saja', description: '', unit: 'kg', isActive: false },
    { id: '2', name: 'Bed Cover', description: '', unit: 'pcs', isActive: false },
    { id: '3', name: 'Setrika Saja', description: '', unit: 'kg', isActive: true },
    { id: '4', name: 'Bed Cover', description: '', unit: 'pcs', isActive: true },
  ]

  const sorted = filterServices(services)
  assert.deepEqual(
    sorted.map((service) => `${service.isActive ? 'aktif' : 'nonaktif'}:${service.name}`),
    ['aktif:Bed Cover', 'aktif:Setrika Saja', 'nonaktif:Bed Cover', 'nonaktif:Setrika Saja'],
  )

  assert.deepEqual(
    filterServices(services, { status: 'inactive' }).map((service) => service.id),
    ['2', '1'],
  )
})

test('filterServices tidak mengubah array sumber', () => {
  const services = [
    { id: '1', name: 'Z', description: '', unit: 'kg', isActive: true },
    { id: '2', name: 'A', description: '', unit: 'kg', isActive: true },
  ]

  filterServices(services)
  assert.deepEqual(services.map((service) => service.id), ['1', '2'])
})
