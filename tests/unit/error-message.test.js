import test from 'node:test'
import assert from 'node:assert/strict'

import { errorMessage } from '../../src/lib/error-message.js'

const FALLBACK = 'Permintaan gagal, silakan coba lagi'

test('errorMessage meneruskan pesan bisnis yang aman', () => {
  assert.equal(
    errorMessage(new Error('Layanan tidak ditemukan')),
    'Layanan tidak ditemukan',
  )
})

test('errorMessage memetakan error validasi Zod yang dikirim sebagai string JSON', () => {
  const raw = JSON.stringify([
    {
      code: 'too_small',
      path: ['name'],
      message: 'Too small: expected string to have >=2 characters',
    },
    {
      code: 'too_big',
      path: ['price'],
      message: 'Too big: expected number to be <=9999999999.99',
    },
  ])

  assert.equal(errorMessage(new Error(raw)), 'Nama layanan minimal 2 karakter.')
})

test('errorMessage memetakan error validasi dari properti issues', () => {
  const error = Object.assign(new Error('Validation failed'), {
    issues: [
      { code: 'not_multiple_of', path: ['items', 0, 'quantity'], message: 'Invalid input' },
    ],
  })

  assert.equal(
    errorMessage(error),
    'Nilai memiliki angka desimal yang terlalu banyak.',
  )
})

test('errorMessage tidak meneruskan pesan validator Inggris mentah ke pengguna', () => {
  assert.equal(errorMessage(new Error('Too small: expected string to have >=2 characters')), FALLBACK)
  assert.equal(errorMessage(new Error('Invalid input: expected number, received string')), FALLBACK)
  assert.equal(errorMessage(new Error('expected string, received undefined')), FALLBACK)
})

test('errorMessage menyembunyikan detail SQL, RLS, dan token', () => {
  const leaks = [
    'duplicate key value violates unique constraint "orders_pkey"',
    'new row violates row-level security policy for table "payments"',
    'syntax error at or near "select"',
    'permission denied for table profiles',
    'PGRST301: JWT expired',
    'TypeError: Cannot read properties of undefined',
    'Pesan dengan\nbeberapa baris internal',
  ]

  for (const leak of leaks) {
    assert.equal(errorMessage(new Error(leak)), FALLBACK, `pesan bocor: ${leak}`)
  }
})

test('errorMessage memetakan kegagalan jaringan ke langkah yang bisa dilakukan', () => {
  assert.match(
    errorMessage(new Error('TypeError: Failed to fetch')),
    /tidak dapat menghubungi server/i,
  )
  assert.match(
    errorMessage(new Error('NetworkError when attempting to fetch resource.')),
    /tidak dapat menghubungi server/i,
  )
})

test('errorMessage memetakan data tidak lengkap dan JSON error yang aman', () => {
  assert.match(
    errorMessage(new Error('expected object, received undefined')),
    /data tidak lengkap/i,
  )

  const nested = JSON.stringify({ message: 'Layanan tidak ditemukan' })
  assert.equal(errorMessage(new Error(nested)), 'Layanan tidak ditemukan')

  const nestedTechnical = JSON.stringify({ message: 'duplicate key value violates unique constraint' })
  assert.equal(errorMessage(new Error(nestedTechnical)), FALLBACK)
})

test('errorMessage mengembalikan fallback untuk input kosong atau bukan error', () => {
  assert.equal(errorMessage(null), FALLBACK)
  assert.equal(errorMessage(undefined), FALLBACK)
  assert.equal(errorMessage(new Error('   ')), FALLBACK)
  assert.equal(errorMessage(new Error(''), 'Gagal menyimpan layanan.'), 'Gagal menyimpan layanan.')
})
