import test from 'node:test'
import assert from 'node:assert/strict'

import {
  addOrderItem,
  calculateOrderItemsTotal,
  formatQuantity,
  ORDER_ITEM_LIMITS,
  orderItemLineTotal,
  parseQuantityInput,
  validateOrderItems,
} from '../../src/lib/order-items.js'

test('parseQuantityInput menerima angka positif maksimal dua desimal', () => {
  assert.deepEqual(parseQuantityInput('2'), { valid: true, value: 2, error: null })
  assert.deepEqual(parseQuantityInput(' 0.5 '), { valid: true, value: 0.5, error: null })
  assert.deepEqual(parseQuantityInput('12.50'), { valid: true, value: 12.5, error: null })
  assert.equal(parseQuantityInput(2.25).value, 2.25)
  assert.equal(parseQuantityInput(String(ORDER_ITEM_LIMITS.quantityMax)).value, 100000)
})

test('parseQuantityInput menolak input kosong, nol, negatif, dan bukan angka', () => {
  for (const raw of ['', '   ', '0', '0.00', '-1', 'abc', '1,5']) {
    const result = parseQuantityInput(raw)
    assert.equal(result.valid, false, `${JSON.stringify(raw)} harus ditolak`)
    assert.ok(result.error)
  }
})

test('parseQuantityInput menolak lebih dari dua desimal dan di atas batas', () => {
  const decimals = parseQuantityInput('1.234')
  assert.equal(decimals.valid, false)
  assert.match(decimals.error, /2 angka desimal/i)

  const overMax = parseQuantityInput('100000.01')
  assert.equal(overMax.valid, false)
  assert.match(overMax.error, /maksimal 100\.000/i)
})

test('orderItemLineTotal dan calculateOrderItemsTotal konsisten dua desimal', () => {
  const item = { quantity: 2.5, unitPrice: 8000.5 }
  assert.equal(orderItemLineTotal(item), 20001.25)
  assert.equal(orderItemLineTotal({ quantity: 0, unitPrice: 8000 }), 0)
  assert.equal(orderItemLineTotal({ quantity: 'abc', unitPrice: 8000 }), 0)

  const items = [
    { quantity: 2, unitPrice: 6000 },
    { quantity: '1.5', unitPrice: 12000.5 },
    { quantity: '0.1', unitPrice: 333.33 },
  ]
  assert.equal(calculateOrderItemsTotal(items), 30034.08)
  assert.equal(calculateOrderItemsTotal([]), 0)
})

test('formatQuantity memakai format desimal Indonesia', () => {
  assert.equal(formatQuantity(2), '2')
  assert.equal(formatQuantity('2.5'), '2,5')
  assert.equal(formatQuantity('invalid'), '0')
})

test('addOrderItem menambahkan layanan baru dengan nilai yang sudah dinormalkan', () => {
  const result = addOrderItem([], {
    serviceId: 'svc-1',
    serviceName: 'Cuci Lipat Kiloan',
    unit: 'kg',
    unitPrice: 6000,
    quantity: '2.5',
  })

  assert.equal(result.ok, true)
  assert.equal(result.merged, false)
  assert.deepEqual(result.items, [
    {
      serviceId: 'svc-1',
      serviceName: 'Cuci Lipat Kiloan',
      unit: 'kg',
      unitPrice: 6000,
      quantity: 2.5,
    },
  ])
})

test('addOrderItem menggabungkan jumlah layanan yang sama tanpa mengubah harga lama', () => {
  const items = [
    {
      serviceId: 'svc-1',
      serviceName: 'Cuci Lipat Kiloan',
      unit: 'kg',
      unitPrice: 6500,
      quantity: '1.5',
    },
  ]

  const result = addOrderItem(items, {
    serviceId: 'svc-1',
    serviceName: 'Nama Baru',
    unit: 'kg',
    unitPrice: 9000,
    quantity: '2',
  })

  assert.equal(result.ok, true)
  assert.equal(result.merged, true)
  assert.equal(result.items.length, 1)
  assert.equal(result.items[0].quantity, 3.5)
  assert.equal(result.items[0].unitPrice, 6500)
  assert.equal(result.items[0].serviceName, 'Cuci Lipat Kiloan')
})

test('addOrderItem menolak hasil penggabungan di atas 100.000', () => {
  const items = [{ serviceId: 'svc-1', quantity: 99999, unitPrice: 6000 }]
  const result = addOrderItem(items, {
    serviceId: 'svc-1',
    quantity: '2',
    unitPrice: 9000,
  })

  assert.equal(result.ok, false)
  assert.equal(result.field, 'quantity')
  assert.match(result.error, /maksimal 100\.000/i)
  assert.equal(result.items, items)
})

test('addOrderItem menolak layanan tanpa serviceId atau jumlah invalid', () => {
  const noService = addOrderItem([], { quantity: '2', unitPrice: 6000 })
  assert.equal(noService.ok, false)
  assert.equal(noService.field, 'service')

  const badQuantity = addOrderItem([], {
    serviceId: 'svc-1',
    quantity: '0',
    unitPrice: 6000,
  })
  assert.equal(badQuantity.ok, false)
  assert.equal(badQuantity.field, 'quantity')
})

test('addOrderItem membatasi jumlah jenis layanan dalam satu pesanan', () => {
  const items = Array.from({ length: ORDER_ITEM_LIMITS.maxItems }, (_, index) => ({
    serviceId: `svc-${index}`,
    serviceName: `Layanan ${index}`,
    unit: 'kg',
    unitPrice: 6000,
    quantity: 1,
  }))

  const result = addOrderItem(items, {
    serviceId: 'svc-baru',
    serviceName: 'Layanan Baru',
    unit: 'kg',
    unitPrice: 7000,
    quantity: '1',
  })

  assert.equal(result.ok, false)
  assert.equal(result.field, 'items')
  assert.match(result.error, /maksimal 50 jenis layanan/i)
})

test('validateOrderItems menandai item yang jumlahnya tidak valid', () => {
  const result = validateOrderItems([
    { serviceId: 'svc-1', quantity: '2' },
    { serviceId: 'svc-2', quantity: '' },
    { serviceId: 'svc-3', quantity: '1.999' },
  ])

  assert.equal(result.valid, false)
  assert.equal(result.itemErrors[0], null)
  assert.match(result.itemErrors[1], /wajib diisi/i)
  assert.match(result.itemErrors[2], /2 angka desimal/i)
  assert.deepEqual(result.quantities, [])
})

test('validateOrderItems menolak daftar kosong dan mengembalikan angka siap kirim', () => {
  const empty = validateOrderItems([])
  assert.equal(empty.valid, false)
  assert.match(empty.error, /minimal satu layanan/i)

  const valid = validateOrderItems([
    { serviceId: 'svc-1', quantity: '2' },
    { serviceId: 'svc-2', quantity: '0.50' },
  ])
  assert.equal(valid.valid, true)
  assert.deepEqual(valid.quantities, [2, 0.5])
})
