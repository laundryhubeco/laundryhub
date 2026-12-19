import test from 'node:test'
import assert from 'node:assert/strict'

import { isNavItemActive } from '../../src/lib/sidebar-active.js'

test('item end hanya aktif pada path persis', () => {
  const dashboard = { to: '/app', end: true }

  assert.equal(isNavItemActive('/app', dashboard), true)
  assert.equal(isNavItemActive('/app/', dashboard), true)
  assert.equal(isNavItemActive('/app/orders', dashboard), false)
})

test('menu Pesanan tetap aktif pada detail tanpa menandai halaman buat pesanan', () => {
  const orders = { to: '/app/orders' }

  assert.equal(isNavItemActive('/app/orders', orders), true)
  assert.equal(isNavItemActive('/app/orders/123', orders), true)
  assert.equal(isNavItemActive('/app/orders/new', orders), false)
  assert.equal(isNavItemActive('/app/orders/new/', orders), false)
})

test('menu Buat pesanan hanya aktif di halaman buat pesanan', () => {
  const newOrder = { to: '/app/orders/new' }

  assert.equal(isNavItemActive('/app/orders/new', newOrder), true)
  assert.equal(isNavItemActive('/app/orders/new/', newOrder), true)
  assert.equal(isNavItemActive('/app/orders', newOrder), false)
  assert.equal(isNavItemActive('/app/orders/123', newOrder), false)
})

test('item non-end aktif untuk subroute biasa', () => {
  const customers = { to: '/app/customers' }

  assert.equal(isNavItemActive('/app/customers', customers), true)
  assert.equal(isNavItemActive('/app/customers/new', customers), true)
  assert.equal(isNavItemActive('/app/customer', customers), false)
})
