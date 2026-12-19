const FALLBACK = 'Permintaan gagal, silakan coba lagi'

const FIELD_MESSAGES = {
  name: {
    too_small: 'Nama layanan minimal 2 karakter.',
    too_big: 'Nama layanan maksimal 150 karakter.',
    invalid_type: 'Nama layanan wajib diisi.',
  },
  description: {
    too_big: 'Keterangan maksimal 1.000 karakter.',
    invalid_type: 'Keterangan tidak valid.',
  },
  unit: {
    invalid_value: 'Satuan layanan tidak tersedia.',
    invalid_type: 'Pilih satuan layanan.',
  },
  price: {
    too_small: 'Harga layanan harus lebih besar dari nol.',
    too_big: 'Harga layanan melebihi batas maksimal.',
    not_multiple_of: 'Harga layanan maksimal memiliki 2 angka desimal.',
    invalid_type: 'Harga layanan wajib diisi.',
  },
  isActive: {
    invalid_type: 'Status layanan tidak valid.',
  },
  items: {
    too_small: 'Tambahkan minimal satu layanan.',
    too_big: 'Jumlah item layanan terlalu banyak.',
    invalid_type: 'Daftar layanan tidak valid.',
  },
  quantity: {
    too_small: 'Jumlah layanan harus lebih besar dari nol.',
    too_big: 'Jumlah layanan terlalu besar.',
    invalid_type: 'Jumlah layanan tidak valid.',
  },
  customerId: {
    invalid_format: 'Pelanggan yang dipilih tidak valid.',
    invalid_type: 'Pilih pelanggan terlebih dahulu.',
  },
  orderId: {
    invalid_format: 'ID pesanan tidak valid.',
  },
}

const GENERIC_ISSUE_MESSAGES = {
  too_small: 'Nilai yang dimasukkan terlalu kecil.',
  too_big: 'Nilai yang dimasukkan terlalu besar.',
  not_multiple_of: 'Nilai memiliki angka desimal yang terlalu banyak.',
  invalid_format: 'Format data tidak valid.',
  invalid_type: 'Data yang dikirim tidak lengkap atau tidak valid.',
  invalid_value: 'Pilihan data tidak tersedia.',
  unrecognized_keys: 'Data memiliki isian yang tidak dikenali.',
}

const TECHNICAL_PATTERN =
  /duplicate key|violates|syntax error|permission denied|row-level security|PGRST\d*|JWT|\bTypeError:|\bReferenceError:|ZodError|Too big:|Too small:|Invalid (?:input|number|uuid|enum|value)|Unrecognized key|expected .* to be|expected .*received|must be a multiple of/i

function describeIssue(issue) {
  if (!issue || typeof issue !== 'object') return null

  const path = Array.isArray(issue.path)
    ? issue.path.filter((part) => typeof part === 'string' || typeof part === 'number')
    : []
  const stringPath = path.join('.')
  const lastKey = [...path].reverse().find((part) => typeof part === 'string')

  const byPath = FIELD_MESSAGES[stringPath] ?? (lastKey ? FIELD_MESSAGES[lastKey] : null)
  if (byPath && typeof issue.code === 'string' && byPath[issue.code]) {
    return byPath[issue.code]
  }

  return (typeof issue.code === 'string' && GENERIC_ISSUE_MESSAGES[issue.code]) || null
}

function messageFromIssues(issues, fallback) {
  if (!Array.isArray(issues) || issues.length === 0) return fallback
  const messages = issues.map(describeIssue).filter(Boolean)
  return messages[0] ?? fallback
}

function cleanMessage(raw, fallback) {
  if (typeof raw !== 'string' || !raw.trim()) return fallback

  if (/\n/.test(raw)) return fallback

  if (/failed to fetch|networkerror|network request failed|load failed|fetch failed/i.test(raw)) {
    return 'Tidak dapat menghubungi server. Pastikan aplikasi/dev server masih berjalan, lalu muat ulang halaman.'
  }

  if (/expected object, received undefined/i.test(raw)) {
    return 'Data tidak lengkap. Silakan muat ulang halaman lalu coba lagi.'
  }

  if (TECHNICAL_PATTERN.test(raw)) return fallback

  return raw.trim()
}

/**
 * Server function melempar validator Zod sebagai string JSON.
 * Fungsi ini mengubahnya jadi pesan Indonesia yang aman untuk pengguna,
 * tanpa meneruskan detail SQL, stack trace, atau pesan validator internal.
 */
export function errorMessage(error, fallback = FALLBACK) {
  if (error && Array.isArray(error.issues)) {
    return messageFromIssues(error.issues, fallback)
  }

  const raw = error?.message
  if (typeof raw !== 'string' || !raw.trim()) return fallback

  if (/failed to fetch|networkerror|network request failed|load failed|fetch failed/i.test(raw)) {
    return 'Tidak dapat menghubungi server. Pastikan aplikasi/dev server masih berjalan, lalu muat ulang halaman.'
  }

  if (/expected object, received undefined/i.test(raw)) {
    return 'Data tidak lengkap. Silakan muat ulang halaman lalu coba lagi.'
  }

  try {
    const parsed = JSON.parse(raw)
    if (Array.isArray(parsed)) return messageFromIssues(parsed, fallback)
    if (parsed && Array.isArray(parsed.issues)) return messageFromIssues(parsed.issues, fallback)
    if (parsed && typeof parsed.message === 'string') {
      return cleanMessage(parsed.message, fallback)
    }
  } catch {
    // Pesan bukan JSON, lanjutkan pembersihan sebagai teks biasa.
  }

  return cleanMessage(raw, fallback)
}
