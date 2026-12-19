import { roundMoney } from './money.js'

export const ORDER_ITEM_LIMITS = {
  quantityMin: 0.01,
  quantityMax: 100000,
  quantityDecimals: 2,
  maxItems: 50,
}

const QUANTITY_PATTERN = /^\d+(?:\.\d{1,2})?$/

/**
 * Validasi jumlah item pesanan sesuai kontrak server: positif, maksimal
 * 100.000, dan maksimal dua angka desimal. Menerima string dari input form
 * maupun angka dari payload order yang sudah tersimpan.
 */
export function parseQuantityInput(raw) {
  const text = String(raw ?? '').trim()

  if (!text) {
    return { valid: false, value: null, error: 'Jumlah wajib diisi.' }
  }

  if (/^\d+\.\d{3,}$/.test(text)) {
    return {
      valid: false,
      value: null,
      error: 'Jumlah maksimal memiliki 2 angka desimal.',
    }
  }

  if (!QUANTITY_PATTERN.test(text)) {
    return {
      valid: false,
      value: null,
      error: 'Gunakan angka positif dengan titik desimal, maksimal 2 angka desimal.',
    }
  }

  const value = Number(text)
  if (!Number.isFinite(value) || value <= 0) {
    return {
      valid: false,
      value: null,
      error: 'Jumlah harus lebih besar dari nol.',
    }
  }

  if (value > ORDER_ITEM_LIMITS.quantityMax) {
    return {
      valid: false,
      value: null,
      error: 'Jumlah maksimal 100.000.',
    }
  }

  return { valid: true, value: roundMoney(value), error: null }
}

export function formatQuantity(value) {
  const number = Number(value)
  if (!Number.isFinite(number)) return '0'
  return new Intl.NumberFormat('id-ID', { maximumFractionDigits: 2 }).format(number)
}

export function orderItemLineTotal(item) {
  const quantity = Number(item?.quantity)
  const unitPrice = Number(item?.unitPrice)
  if (!Number.isFinite(quantity) || !Number.isFinite(unitPrice)) return 0
  if (quantity <= 0 || unitPrice < 0) return 0
  return roundMoney(quantity * unitPrice)
}

export function calculateOrderItemsTotal(items = []) {
  if (!Array.isArray(items)) return 0
  return roundMoney(
    items.reduce((sum, item) => sum + orderItemLineTotal(item), 0),
  )
}

/**
 * Tambahkan layanan ke daftar item. Jika layanan yang sama sudah ada, jumlah
 * digabung dengan mempertahankan harga satuan yang tersimpan pada item lama.
 */
export function addOrderItem(items = [], newItem = {}) {
  if (!newItem.serviceId) {
    return {
      ok: false,
      field: 'service',
      error: 'Pilih layanan terlebih dahulu.',
      items,
    }
  }

  const parsed = parseQuantityInput(newItem.quantity)
  if (!parsed.valid) {
    return { ok: false, field: 'quantity', error: parsed.error, items }
  }

  const existingIndex = items.findIndex(
    (item) => item.serviceId === newItem.serviceId,
  )

  if (existingIndex !== -1) {
    const existing = items[existingIndex]
    const existingQuantity = Number(existing.quantity)
    if (!Number.isFinite(existingQuantity) || existingQuantity <= 0) {
      return {
        ok: false,
        field: 'quantity',
        error: 'Perbaiki jumlah layanan yang sudah ada terlebih dahulu.',
        items,
      }
    }

    const mergedQuantity = roundMoney(existingQuantity + parsed.value)
    if (mergedQuantity > ORDER_ITEM_LIMITS.quantityMax) {
      return {
        ok: false,
        field: 'quantity',
        error: 'Total jumlah untuk layanan ini maksimal 100.000.',
        items,
      }
    }

    const updatedItem = { ...existing, quantity: mergedQuantity }
    return {
      ok: true,
      field: null,
      error: null,
      merged: true,
      item: updatedItem,
      items: items.map((item, index) =>
        index === existingIndex ? updatedItem : item,
      ),
    }
  }

  if (items.length >= ORDER_ITEM_LIMITS.maxItems) {
    return {
      ok: false,
      field: 'items',
      error: 'Maksimal 50 jenis layanan dalam satu pesanan.',
      items,
    }
  }

  const addedItem = {
    serviceId: newItem.serviceId,
    serviceName: newItem.serviceName,
    unit: newItem.unit,
    unitPrice: Number(newItem.unitPrice),
    quantity: parsed.value,
  }

  return {
    ok: true,
    field: null,
    error: null,
    merged: false,
    item: addedItem,
    items: [...items, addedItem],
  }
}

/**
 * Validasi seluruh item sebelum disimpan. Mengembalikan nilai numerik siap
 * kirim ke server serta pesan error per indeks item.
 */
export function validateOrderItems(items = []) {
  if (!Array.isArray(items) || items.length === 0) {
    return {
      valid: false,
      error: 'Tambahkan minimal satu layanan.',
      itemErrors: [],
      quantities: [],
    }
  }

  if (items.length > ORDER_ITEM_LIMITS.maxItems) {
    return {
      valid: false,
      error: 'Maksimal 50 jenis layanan dalam satu pesanan.',
      itemErrors: [],
      quantities: [],
    }
  }

  const parsed = items.map((item) => parseQuantityInput(item.quantity))
  const itemErrors = parsed.map((result) => result.error)
  if (itemErrors.some(Boolean)) {
    return {
      valid: false,
      error: 'Periksa jumlah layanan yang ditandai.',
      itemErrors,
      quantities: [],
    }
  }

  return {
    valid: true,
    error: null,
    itemErrors: [],
    quantities: parsed.map((result) => result.value),
  }
}
