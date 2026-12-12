/**
 * Preferensi lebar sidebar.
 *
 * Disimpan di `localStorage` supaya pilihan pengguna bertahan setelah muat
 * ulang. Dibaca lewat `useSyncExternalStore` agar markup dari server tetap
 * aman: server selalu merender sidebar terbuka, lalu klien menyesuaikan.
 */

import { useSyncExternalStore } from 'react'

const STORAGE_KEY = 'laundryhub.sidebar-collapsed'
const listeners = new Set()
let memoryPreference = null

function readPreference() {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY)
    if (stored !== null) return stored === 'true'
  } catch {
    // Penyimpanan diblokir (mode privat): pakai nilai di memori saja.
  }
  return memoryPreference ?? false
}

function subscribe(listener) {
  listeners.add(listener)
  const handleStorage = (event) => {
    if (event.key === STORAGE_KEY) listener()
  }
  window.addEventListener('storage', handleStorage)
  return () => {
    listeners.delete(listener)
    window.removeEventListener('storage', handleStorage)
  }
}

export function setSidebarCollapsed(collapsed) {
  memoryPreference = collapsed
  try {
    window.localStorage.setItem(STORAGE_KEY, String(collapsed))
  } catch {
    // Preferensi tetap berlaku selama sesi ini.
  }
  listeners.forEach((listener) => listener())
}

export function useSidebarCollapsed() {
  return useSyncExternalStore(subscribe, readPreference, () => false)
}
