import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))
const migration = readFileSync(
  path.join(root, 'drizzle/0014_snapshot_order_service_prices.sql'),
  'utf8',
)

test('order total and item rows consume one service snapshot payload', () => {
  const prepareBody = migration.match(
    /CREATE OR REPLACE FUNCTION public\.lh_prepare_order_items[\s\S]*?\n\$\$;/,
  )?.[0]
  const insertBody = migration.match(
    /CREATE OR REPLACE FUNCTION public\.lh_insert_order_items[\s\S]*?\n\$\$;/,
  )?.[0]
  const createBody = migration.match(
    /CREATE OR REPLACE FUNCTION public\.create_order[\s\S]*?\n\$\$;/,
  )?.[0]
  const updateBody = migration.match(
    /CREATE OR REPLACE FUNCTION public\.update_order_details[\s\S]*?\n\$\$;/,
  )?.[0]

  assert.ok(prepareBody)
  assert.ok(insertBody)
  assert.ok(createBody)
  assert.ok(updateBody)

  assert.match(
    prepareBody,
    /IF p_items IS NULL OR jsonb_typeof\(p_items\) <> 'array' THEN[\s\S]*?END IF;\s*IF jsonb_array_length\(p_items\) = 0 THEN/,
  )
  // Static verification only: one SQL snapshot computes each line and its sum.
  assert.match(prepareBody, /service_snapshot AS MATERIALIZED[\s\S]*round\(s\.price, 2\).*AS unit_price/)
  assert.match(prepareBody, /round\(quantity \* unit_price, 2\).*AS line_total/)
  assert.equal((prepareBody.match(/s\.price/g) ?? []).length, 1)
  assert.match(prepareBody, /sum\(line_total\).*INTO v_count, v_snapshot, v_total/s)
  assert.match(prepareBody, /jsonb_build_object\([\s\S]*'lineTotal', line_total/)

  // The item inserter uses saved values and does not query services again.
  assert.match(insertBody, /v_item ->> 'unitPrice'/)
  assert.match(insertBody, /v_item ->> 'lineTotal'/)
  assert.doesNotMatch(insertBody, /FROM public\.services/)

  // Both write paths pass the same snapshot-derived total and item payload.
  assert.match(createBody, /v_snapshot := public\.lh_prepare_order_items\(p_items\)/)
  assert.match(createBody, /v_total := \(v_snapshot ->> 'total'\)/)
  assert.match(createBody, /lh_insert_order_items\(v_order_id, v_snapshot\)/)
  assert.match(updateBody, /v_snapshot := public\.lh_prepare_order_items\(p_items\)/)
  assert.match(updateBody, /v_total := \(v_snapshot ->> 'total'\)/)
  assert.match(updateBody, /lh_insert_order_items\(p_order_id, v_snapshot\)/)
})

test('migration mempertahankan aturan pembayaran dan membatasi helper internal', () => {
  const updateBody = migration.match(
    /CREATE OR REPLACE FUNCTION public\.update_order_details[\s\S]*?\n\$\$;/,
  )?.[0]

  assert.match(updateBody, /EXISTS \(SELECT 1 FROM public\.payments WHERE order_id = p_order_id\)/)
  assert.match(updateBody, /Pesanan dengan pembayaran tidak dapat mengubah layanan/)
  assert.match(
    migration,
    /REVOKE ALL ON FUNCTION public\.lh_prepare_order_items\(jsonb\) FROM PUBLIC, anon, authenticated/,
  )
})

test('services reconciliation preserves existing prices and documents null timestamp backfill', () => {
  const sql = readFileSync(
    path.join(root, 'drizzle/0015_reconcile_services_schema.sql'),
    'utf8',
  )

  assert.match(sql, /UPDATE public\.services[\s\S]*SET created_at = now\(\)[\s\S]*WHERE created_at IS NULL/)
  assert.match(sql, /ALTER COLUMN created_at SET NOT NULL/)
  assert.match(sql, /CHECK \(price >= 0\) NOT VALID/)
  assert.doesNotMatch(sql, /UPDATE public\.services[\s\S]*SET price\s*=/)
})

test('journal registers new forward migrations sequentially', () => {
  const journal = JSON.parse(
    readFileSync(path.join(root, 'drizzle/meta/_journal.json'), 'utf8'),
  )
  const entries = journal.entries

  entries.forEach((entry, index) => {
    assert.equal(entry.idx, index)
  })
  assert.equal(entries.at(-4).idx, 18)
  assert.equal(entries.at(-4).tag, '0018_grant_scoped_profile_service_writes')
  assert.equal(entries.at(-3).idx, 19)
  assert.equal(entries.at(-3).tag, '0019_validate_existing_constraints')
  assert.equal(entries.at(-2).idx, 20)
  assert.equal(entries.at(-2).tag, '0020_single_owner_and_oauth_profile')
  assert.equal(entries.at(-1).idx, 21)
  assert.equal(entries.at(-1).tag, '0021_grant_owner_service_delete')
})
