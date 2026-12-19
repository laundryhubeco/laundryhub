/**
 * Token animasi bersama (lihat DESIGN.md §9).
 *
 * Hierarki:
 * - micro 140ms ease-out: umpan balik sentuh/tekan
 * - state-change 200ms cubic-bezier(0.2, 0, 0, 1): perubahan state/data
 * - scroll-reveal 480ms ease-out expo: sekali, hanya landing/presentasional
 * - hero-choreography 600–700ms ease-out expo: hero landing
 */

export const easeOutExpo = [0.22, 1, 0.36, 1]
export const easeState = [0.2, 0, 0, 1]

export const micro = { duration: 0.14, ease: 'easeOut' }
export const stateChange = { duration: 0.2, ease: easeState }
export const revealTiming = { duration: 0.48, ease: easeOutExpo }
export const heroTiming = { duration: 0.68, ease: easeOutExpo }

export const spring = {
  type: 'spring',
  stiffness: 380,
  damping: 32,
  mass: 0.8,
}

export const softSpring = {
  type: 'spring',
  stiffness: 260,
  damping: 28,
  mass: 0.9,
}

export const fadeUp = {
  hidden: { opacity: 0, y: 8 },
  show: { opacity: 1, y: 0, transition: stateChange },
}

export const fadeIn = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: stateChange },
}

export const scaleIn = {
  hidden: { opacity: 0, scale: 0.97 },
  show: { opacity: 1, scale: 1, transition: stateChange },
}

export const stagger = (delay = 0.045, start = 0.02) => ({
  hidden: {},
  show: { transition: { staggerChildren: delay, delayChildren: start } },
})

export const rowVariant = {
  hidden: { opacity: 0, y: 6 },
  show: { opacity: 1, y: 0, transition: stateChange },
}

export const cardVariant = {
  hidden: { opacity: 0, y: 8 },
  show: { opacity: 1, y: 0, transition: stateChange },
}

export const pageVariants = {
  initial: { opacity: 0 },
  animate: { opacity: 1, transition: { duration: 0.16, ease: easeState } },
  exit: { opacity: 0, transition: { duration: 0.12, ease: easeState } },
}

export const stepVariants = {
  hidden: { opacity: 0, x: 12 },
  show: { opacity: 1, x: 0, transition: stateChange },
  exit: { opacity: 0, x: -8, transition: { duration: 0.14, ease: easeOutExpo } },
}

export const backdropVariants = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: { duration: 0.2, ease: easeState } },
  exit: { opacity: 0, transition: { duration: 0.15, ease: easeState } },
}

export const modalVariants = {
  hidden: { opacity: 0, y: 16, scale: 0.98 },
  show: { opacity: 1, y: 0, scale: 1, transition: stateChange },
  exit: { opacity: 0, y: 12, scale: 0.985, transition: { duration: 0.15, ease: easeState } },
}

export const popVariants = {
  hidden: { opacity: 0, y: -6, scale: 0.98 },
  show: { opacity: 1, y: 0, scale: 1, transition: stateChange },
  exit: { opacity: 0, y: -4, scale: 0.985, transition: { duration: 0.14, ease: easeState } },
}

export const toastVariants = {
  hidden: { opacity: 0, y: 12 },
  show: { opacity: 1, y: 0, transition: stateChange },
  exit: { opacity: 0, x: 20, transition: { duration: 0.14, ease: easeState } },
}

export const drawerVariants = {
  hidden: { x: '-100%' },
  show: { x: 0, transition: stateChange },
  exit: { x: '-100%', transition: { duration: 0.18, ease: easeOutExpo } },
}

/** Reveal sekali saat elemen masuk viewport (khusus landing/presentasional). */
export const reveal = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0, transition: revealTiming },
}

/** Choreography hero landing. */
export const heroRise = {
  hidden: { opacity: 0, y: 20 },
  show: { opacity: 1, y: 0, transition: heroTiming },
}
