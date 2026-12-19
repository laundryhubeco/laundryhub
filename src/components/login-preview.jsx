import { useEffect, useState } from 'react'

import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { Check, Pause, Play } from 'lucide-react'

import { StatusBadge } from '@/components/ui'
import { ORDER_STATUS_LABELS, ORDER_STATUSES } from '@/lib/constants'
import { easeOutExpo, stateChange } from '@/lib/motion'

const QUEUE = [
  { service: 'Cuci Lipat Kiloan', detail: '2 kg', status: 'received' },
  { service: 'Bed Cover', detail: '1 pcs', status: 'ironing' },
]

const STATUS_DOT = {
  received: 'bg-brand',
  washing: 'bg-status-washing',
  drying: 'bg-warning',
  ironing: 'bg-status-ironing',
  completed: 'bg-success',
}

const STEP_DELAY = 3000

export function LoginPreview() {
  const [stageIndex, setStageIndex] = useState(1)
  const [paused, setPaused] = useState(false)
  // Panel ini hanya tampil mulai `lg`; tanpa penjaga ini interval tetap jalan
  // di mobile untuk elemen yang tidak terlihat.
  const [canAutoPlay, setCanAutoPlay] = useState(false)
  const reduceMotion = useReducedMotion()
  const stage = ORDER_STATUSES[stageIndex]
  const autoPlay = canAutoPlay && !paused && !reduceMotion
  const progress = (stageIndex / (ORDER_STATUSES.length - 1)) * 100

  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 1024px)')
    const sync = () => {
      setCanAutoPlay(desktop.matches && document.visibilityState === 'visible')
    }

    sync()
    desktop.addEventListener('change', sync)
    document.addEventListener('visibilitychange', sync)

    return () => {
      desktop.removeEventListener('change', sync)
      document.removeEventListener('visibilitychange', sync)
    }
  }, [])

  useEffect(() => {
    if (!autoPlay) return undefined

    const timer = setInterval(() => {
      setStageIndex((current) => (current + 1) % ORDER_STATUSES.length)
    }, STEP_DELAY)

    return () => clearInterval(timer)
  }, [autoPlay])

  const selectStage = (index) => {
    setStageIndex(index)
    setPaused(true)
  }

  return (
    <aside
      aria-labelledby="login-preview-title"
      className="hidden min-w-0 flex-col border-l border-line bg-surface-subtle px-8 py-8 lg:flex xl:px-12 xl:py-10"
    >
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs font-semibold text-ink">Pratinjau operasional</p>
        <span className="inline-flex items-center gap-1.5 rounded-md border border-line bg-surface px-2.5 py-1 text-[11px] font-semibold text-muted">
          <span aria-hidden="true" className="size-1.5 rounded-full bg-brand" />
          Contoh tampilan
        </span>
      </div>

      <div className="flex flex-1 flex-col justify-center py-7">
        <div>
          <h2
            id="login-preview-title"
            className="max-w-[20rem] text-balance text-[28px] font-bold leading-[1.2] tracking-[-.03em] text-ink"
          >
            Satu papan untuk setiap tahap cucian.
          </h2>
          <p className="mt-3 max-w-[30rem] text-sm leading-6 text-muted">
            Status pesanan bergerak dari diterima sampai siap diambil, tanpa perlu bertanya ulang.
          </p>
        </div>

        <div className="mt-7 rounded-[12px] border border-line bg-surface p-5">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <p className="text-xs font-semibold text-muted">Pesanan contoh</p>
              <p className="mt-0.5 font-mono text-xs font-semibold text-ink">LH-2026-••••</p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              <AnimatePresence mode="wait" initial={false}>
                <motion.span
                  key={stage}
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  transition={{ duration: reduceMotion ? 0 : 0.16 }}
                  className="inline-flex"
                >
                  <StatusBadge status={stage} size="compact" />
                </motion.span>
              </AnimatePresence>
              <button
                type="button"
                aria-label={paused ? 'Putar pratinjau' : 'Jeda pratinjau'}
                aria-pressed={paused}
                onClick={() => setPaused((current) => !current)}
                className="grid size-11 shrink-0 place-items-center rounded-[10px] border border-line bg-surface text-muted transition-colors hover:border-control hover:bg-canvas hover:text-ink motion-reduce:hidden"
              >
                {paused ? (
                  <Play aria-hidden="true" className="size-4" />
                ) : (
                  <Pause aria-hidden="true" className="size-4" />
                )}
              </button>
            </div>
          </div>

          <div className="mt-4">
            <p className="text-base font-bold text-ink">Cuci Setrika Kiloan</p>
            <p className="mt-0.5 text-sm text-muted">3,5 kg · Pesanan walk-in</p>
          </div>

          <div className="mt-5">
            <div className="relative mx-[10%] mb-2.5 h-0.5 rounded-full bg-line" aria-hidden="true">
              <motion.span
                initial={false}
                animate={{ width: `${progress}%` }}
                transition={reduceMotion ? { duration: 0 } : { duration: 0.45, ease: easeOutExpo }}
                className="absolute inset-y-0 left-0 rounded-full bg-brand"
              />
            </div>

            <ol className="grid grid-cols-5 gap-1" aria-label="Tahap pesanan contoh">
              {ORDER_STATUSES.map((status, index) => {
                const active = index === stageIndex
                const done = index < stageIndex
                return (
                  <li key={status} className="min-w-0">
                    <button
                      type="button"
                      aria-label={`Tahap ${index + 1}: ${ORDER_STATUS_LABELS[status]}`}
                      aria-current={active ? 'step' : undefined}
                      onClick={() => selectStage(index)}
                      className="flex min-h-11 w-full flex-col items-center gap-1 rounded-lg px-0.5 py-1 text-center transition-colors hover:bg-surface-subtle"
                    >
                      <motion.span
                        animate={{ scale: active && !reduceMotion ? 1.05 : 1 }}
                        transition={reduceMotion ? { duration: 0 } : stateChange}
                        className={`grid size-7 place-items-center rounded-full text-[11px] font-bold ${
                          done
                            ? 'bg-success text-white'
                            : active
                              ? 'bg-brand text-white ring-2 ring-brand/20'
                              : 'bg-surface text-muted ring-1 ring-line'
                        }`}
                      >
                        {done ? <Check aria-hidden="true" className="size-3.5" /> : index + 1}
                      </motion.span>
                      <span
                        className={`text-[10px] font-semibold leading-[1.2] xl:text-[11px] ${
                          active ? 'text-brand' : 'text-muted'
                        }`}
                      >
                        {ORDER_STATUS_LABELS[status]}
                      </span>
                    </button>
                  </li>
                )
              })}
            </ol>
          </div>

          <div className="mt-4 flex items-center justify-between gap-3 border-t border-line pt-3.5 text-xs">
            <span className="text-muted">
              {stage === 'completed' ? 'Siap diambil' : 'Estimasi selesai'}
            </span>
            <span className="font-semibold text-ink">
              {stage === 'completed' ? 'Hari ini' : 'Hari ini, 14.00'}
            </span>
          </div>
        </div>

        <div className="mt-5 hidden [@media(min-height:860px)]:block">
          <p className="text-xs font-semibold text-muted">Antrean berikutnya</p>
          <ul className="mt-2 divide-y divide-line rounded-[12px] border border-line bg-surface px-4">
            {QUEUE.map((item) => (
              <li key={item.service} className="flex items-center justify-between gap-3 py-2.5">
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-ink">{item.service}</p>
                  <p className="text-xs text-muted">{item.detail}</p>
                </div>
                <span className="inline-flex shrink-0 items-center gap-1.5 text-xs font-semibold text-muted">
                  <span
                    aria-hidden="true"
                    className={`size-1.5 rounded-full ${STATUS_DOT[item.status]}`}
                  />
                  {ORDER_STATUS_LABELS[item.status]}
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </aside>
  )
}
