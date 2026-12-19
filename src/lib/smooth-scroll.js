import { useEffect } from 'react'

import { useRouterState } from '@tanstack/react-router'
import Lenis from 'lenis'

let activeLenis = null
let lockCount = 0

/** Hentikan sementara Lenis saat modal/drawer fullscreen terbuka. */
export function pauseSmoothScroll() {
  lockCount += 1
  if (activeLenis) activeLenis.stop()
}

/** Aktifkan kembali Lenis setelah semua modal/drawer ditutup. */
export function resumeSmoothScroll() {
  lockCount = Math.max(0, lockCount - 1)
  if (lockCount === 0 && activeLenis) activeLenis.start()
}

export function scrollToTop(immediate = true) {
  if (activeLenis) {
    activeLenis.scrollTo(0, { immediate })
    return
  }
  if (typeof window !== 'undefined') window.scrollTo({ top: 0, behavior: 'auto' })
}

/**
 * Inersia smooth-scrolling untuk landing page saja.
 *
 * Halaman operasional `/app/*` memakai scroll native agar tabel dan daftar
 * panjang tetap presisi. Lenis hanya aktif di klien, menghormati
 * `prefers-reduced-motion`, dan langsung dibersihkan saat rute berpindah.
 */
export function useSmoothScroll() {
  const pathname = useRouterState({ select: (state) => state.location.pathname })
  const isLanding = pathname === '/'

  useEffect(() => {
    if (!isLanding) return undefined

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (prefersReduced) return undefined

    const lenis = new Lenis({
      duration: 1.05,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
      touchMultiplier: 1.25,
      wheelMultiplier: 0.9,
      autoRaf: false,
    })

    activeLenis = lenis
    if (lockCount > 0) lenis.stop()

    let rafId = 0
    const raf = (time) => {
      lenis.raf(time)
      rafId = window.requestAnimationFrame(raf)
    }
    rafId = window.requestAnimationFrame(raf)

    // Gulir mulus untuk tautan anchor di halaman yang sama.
    const handleAnchorClick = (event) => {
      const anchor = event.target.closest?.('a[href^="#"]')
      if (!anchor) return
      const hash = anchor.getAttribute('href')
      if (!hash || hash === '#') return
      const target = document.querySelector(hash)
      if (!target) return
      event.preventDefault()
      lenis.scrollTo(target, { offset: -76, duration: 1.05 })
      window.history.replaceState(window.history.state, '', hash)
    }

    document.addEventListener('click', handleAnchorClick)

    return () => {
      document.removeEventListener('click', handleAnchorClick)
      window.cancelAnimationFrame(rafId)
      if (activeLenis === lenis) activeLenis = null
      lenis.destroy()
    }
  }, [isLanding])

  useEffect(() => {
    scrollToTop(true)
  }, [pathname])
}
