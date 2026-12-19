import { SERVICE_UNITS } from './constants.js'

export const SERVICE_UNIT_DOTS = {
  kg: 'bg-brand',
  pcs: 'bg-status-washing',
  pasang: 'bg-status-ironing',
}

export const SERVICE_LIMITS = {
  nameMin: 2,
  nameMax: 150,
  descriptionMax: 1000,
  priceMax: 9999999999.99,
  priceDecimals: 2,
  quantityMax: 100000,
}

const PRICE_PATTERN = /^\d+(?:\.\d{1,2})?$/

/**
 * Validasi form layanan disamakan dengan kontrak Zod di server function.
 * Mengembalikan error per field dan data yang sudah dinormalkan.
 */
export function validateServiceForm(form = {}) {
  const errors = {}
  const name = String(form.name ?? '').trim()
  const description = String(form.description ?? '').trim()
  const unit = String(form.unit ?? '')
  const rawPrice = String(form.price ?? '').trim()

  if (name.length < SERVICE_LIMITS.nameMin) {
    errors.name = 'Nama layanan minimal 2 karakter.'
  } else if (name.length > SERVICE_LIMITS.nameMax) {
    errors.name = 'Nama layanan maksimal 150 karakter.'
  }

  if (description.length > SERVICE_LIMITS.descriptionMax) {
    errors.description = 'Keterangan maksimal 1.000 karakter.'
  }

  if (!SERVICE_UNITS.includes(unit)) {
    errors.unit = 'Pilih satuan yang tersedia.'
  }

  if (!rawPrice) {
    errors.price = 'Harga layanan wajib diisi.'
  } else if (/^\d+\.\d{3,}$/.test(rawPrice)) {
    errors.price = 'Harga maksimal memiliki 2 angka desimal.'
  } else if (!PRICE_PATTERN.test(rawPrice)) {
    errors.price = 'Gunakan angka positif tanpa pemisah ribuan, maksimal 2 desimal.'
  } else {
    const price = Number(rawPrice)
    if (!Number.isFinite(price) || price > SERVICE_LIMITS.priceMax) {
      errors.price = 'Harga melebihi batas maksimal Rp9.999.999.999,99.'
    } else if (price <= 0) {
      errors.price = 'Harga layanan harus lebih besar dari nol.'
    }
  }

  if (Object.keys(errors).length > 0) {
    return { valid: false, errors, data: null }
  }

  return {
    valid: true,
    errors: {},
    data: {
      name,
      description: description || null,
      unit,
      price: Number(rawPrice),
      isActive: Boolean(form.isActive),
    },
  }
}

export function serviceStatusCounts(services = []) {
  return services.reduce(
    (counts, service) => {
      counts.all += 1
      if (service.isActive) counts.active += 1
      else counts.inactive += 1
      return counts
    },
    { all: 0, active: 0, inactive: 0 },
  )
}

/**
 * Filter katalog owner di sisi klien. Layanan aktif selalu tampil lebih dulu,
 * lalu diurutkan menurut nama agar daftar tidak melompat mengikuti urutan API.
 */
export function filterServices(services = [], { query = '', status = 'all' } = {}) {
  const normalizedQuery = String(query).trim().toLocaleLowerCase('id-ID')

  return services
    .filter((service) => {
      if (status === 'active' && !service.isActive) return false
      if (status === 'inactive' && service.isActive) return false
      if (!normalizedQuery) return true

      const searchable = [service.name, service.description, service.unit]
        .filter(Boolean)
        .join(' ')
        .toLocaleLowerCase('id-ID')
      return searchable.includes(normalizedQuery)
    })
    .sort((a, b) => {
      if (a.isActive !== b.isActive) return a.isActive ? -1 : 1
      return a.name.localeCompare(b.name, 'id-ID', { sensitivity: 'base' })
    })
}
