import { Children, cloneElement, useEffect, useId, useRef, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'

import { Link } from '@tanstack/react-router'
import { AnimatePresence, motion } from 'framer-motion'
import {
  AlertCircle,
  ArrowLeft,
  Check,
  CheckCircle2,
  Circle,
  CreditCard,
  Inbox,
  Loader2,
  RefreshCw,
  Search,
  Shirt,
  WashingMachine,
  Wind,
  X,
} from 'lucide-react'

import {
  ORDER_STATUS_LABELS,
  PAYMENT_METHOD_LABELS,
} from '@/lib/constants'
import { formatDateTime } from '@/lib/format'
import { backdropVariants, modalVariants, stateChange } from '@/lib/motion'
import { pauseSmoothScroll, resumeSmoothScroll } from '@/lib/smooth-scroll'
import { AnimatedNumber } from '@/components/animated-number'

const cx = (...values) => values.filter(Boolean).join(' ')

/* -------------------------------------------------------------------------- */
/* Button                                                                     */
/* -------------------------------------------------------------------------- */

const BUTTON_BASE =
  'inline-flex min-h-11 select-none items-center justify-center gap-2 whitespace-nowrap rounded-[10px] px-4 text-sm font-semibold tracking-[-0.01em] transition-[background-color,border-color,color,box-shadow,transform] duration-150 ease-out hover:-translate-y-px active:translate-y-0 disabled:translate-y-0 disabled:cursor-not-allowed'

const BUTTON_VARIANTS = {
  primary:
    'border border-brand-dark/25 bg-brand text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.2),0_1px_2px_rgba(15,23,42,0.18)] hover:bg-brand-dark hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.16),0_4px_12px_rgba(37,99,235,0.3)] active:bg-brand-dark active:shadow-[inset_0_1px_2px_rgba(15,23,42,0.3)] disabled:border-brand-container disabled:bg-brand-container disabled:text-brand-on-container disabled:shadow-none',
  secondary:
    'border border-control bg-surface text-ink shadow-[0_1px_2px_rgba(15,23,42,0.04)] hover:border-brand hover:bg-brand-container/35 hover:text-brand-on-container hover:shadow-[0_2px_8px_rgba(37,99,235,0.12)] active:border-brand active:bg-brand-container/60 disabled:border-line disabled:bg-surface-subtle disabled:text-muted disabled:shadow-none',
  ghost:
    'text-brand hover:bg-brand-container/70 hover:text-brand-on-container active:bg-brand-container disabled:text-muted',
  dangerGhost:
    'text-danger hover:bg-danger-container hover:text-danger-on-container active:bg-danger-container disabled:text-muted',
  danger:
    'border border-danger-dark/25 bg-danger text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.16),0_1px_2px_rgba(15,23,42,0.18)] hover:bg-danger-dark hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.16),0_4px_12px_rgba(220,38,38,0.28)] active:bg-danger-dark active:shadow-[inset_0_1px_2px_rgba(15,23,42,0.3)] disabled:border-danger-container disabled:bg-danger-container disabled:text-danger-on-container disabled:shadow-none',
}

export function Button({
  variant = 'primary',
  icon: Icon,
  loading = false,
  fullWidth = false,
  className,
  children,
  disabled,
  ...props
}) {
  return (
    <button
      type={props.type ?? 'button'}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      className={cx(
        BUTTON_BASE,
        BUTTON_VARIANTS[variant],
        fullWidth && 'w-full',
        className,
      )}
      {...props}
    >
      {loading ? (
        <Loader2 aria-hidden="true" className="size-[18px] animate-spin" />
      ) : Icon ? (
        <Icon aria-hidden="true" className="size-[18px] shrink-0" />
      ) : null}
      {children}
    </button>
  )
}

export function ButtonLink({
  variant = 'primary',
  icon: Icon,
  fullWidth = false,
  className,
  children,
  to,
  ...props
}) {
  return (
    <Link
      to={to}
      className={cx(
        BUTTON_BASE,
        BUTTON_VARIANTS[variant],
        fullWidth && 'w-full',
        className,
      )}
      {...props}
    >
      {Icon ? <Icon aria-hidden="true" className="size-[18px] shrink-0" /> : null}
      {children}
    </Link>
  )
}

export function IconButton({ label, icon: Icon, className, ...props }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={cx(
        'grid size-11 shrink-0 place-items-center rounded-[10px] border border-control bg-surface text-ink shadow-[0_1px_2px_rgba(15,23,42,0.04)] transition-[background-color,border-color,color,box-shadow] duration-150 ease-out hover:border-brand hover:bg-brand-container/35 hover:text-brand hover:shadow-[0_2px_8px_rgba(37,99,235,0.12)] active:bg-brand-container/60 disabled:cursor-not-allowed disabled:border-line disabled:bg-surface-subtle disabled:text-muted disabled:shadow-none',
        className,
      )}
      {...props}
    >
      <Icon aria-hidden="true" className="size-5" />
    </button>
  )
}

/* -------------------------------------------------------------------------- */
/* Form fields                                                                */
/* -------------------------------------------------------------------------- */

export function Field({ label, htmlFor, hint, error, required, labelAction, children }) {
  const describedBy = [hint ? `${htmlFor}-hint` : null, error ? `${htmlFor}-error` : null]
    .filter(Boolean)
    .join(' ') || undefined

  const field = Children.only(children)
  const enhancedField =
    field && typeof field === 'object' && field.type !== 'div'
      ? cloneElement(field, {
          'aria-describedby': describedBy,
          'aria-invalid': error ? 'true' : field.props['aria-invalid'],
        })
      : children

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between gap-3">
        <label htmlFor={htmlFor} className="text-sm font-semibold text-ink">
          {label}
          {required ? <span className="ml-1 text-danger">*</span> : null}
        </label>
        {labelAction}
      </div>
      {enhancedField}
      {error ? (
        <p id={`${htmlFor}-error`} role="alert" className="text-sm font-medium text-danger">
          {error}
        </p>
      ) : hint ? (
        <p id={`${htmlFor}-hint`} className="text-sm text-muted">{hint}</p>
      ) : null}
    </div>
  )
}

const fieldClass =
  'min-h-12 w-full rounded-lg border border-control bg-surface px-3 text-base text-ink placeholder:text-muted transition-[border-color,box-shadow] duration-150 focus:border-brand focus:ring-3 focus:ring-brand/20 disabled:cursor-not-allowed disabled:bg-canvas disabled:text-muted'

export function Input({ error, className, ...props }) {
  return (
    <input
      className={cx(fieldClass, error && 'border-danger', className)}
      aria-invalid={error ? 'true' : undefined}
      {...props}
    />
  )
}

export function Textarea({ error, className, rows = 4, ...props }) {
  return (
    <textarea
      rows={rows}
      className={cx(fieldClass, 'py-3', error && 'border-danger', className)}
      aria-invalid={error ? 'true' : undefined}
      {...props}
    />
  )
}

export function Select({ options, placeholder, className, ...props }) {
  return (
    <select
      className={cx(fieldClass, className)}
      {...props}
    >
      {placeholder ? <option value="">{placeholder}</option> : null}
      {(options ?? []).map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  )
}

/* -------------------------------------------------------------------------- */
/* Layout & display                                                           */
/* -------------------------------------------------------------------------- */

export function Card({ className, children, ...props }) {
  return (
    <section
      className={cx('rounded-card border border-line bg-surface shadow-card', className)}
      {...props}
    >
      {children}
    </section>
  )
}

export function PageHeader({ title, subtitle, action, showBack = false, onBack }) {
  return (
    <header className="mb-6 flex min-w-0 flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
      <div className="flex min-w-0 items-start gap-3">
        {showBack ? (
          <IconButton label="Kembali" icon={ArrowLeft} onClick={onBack} />
        ) : null}
        <div className="min-w-0">
          <h1 className="text-2xl font-bold tracking-tight text-ink sm:text-[28px] sm:leading-9">
            {title}
          </h1>
          {subtitle ? <p className="mt-1 max-w-3xl text-sm text-muted sm:text-base">{subtitle}</p> : null}
        </div>
      </div>
      {action ? (
        <div className="w-full shrink-0 [&>a]:w-full [&>button]:w-full sm:w-auto sm:[&>a]:w-auto sm:[&>button]:w-auto">
          {action}
        </div>
      ) : null}
    </header>
  )
}

export function SectionTitle({ children, action }) {
  return (
    <div className="mb-3 flex items-center justify-between gap-3">
      <h2 className="text-lg font-bold text-ink">{children}</h2>
      {action}
    </div>
  )
}

export function StatCard({ label, value, icon: Icon, tone = 'brand', hint, format = 'number' }) {
  const tones = {
    brand: 'border border-brand/15 bg-brand-container text-brand-on-container',
    success: 'border border-success/20 bg-success-container text-success-on-container',
    warning: 'border border-warning/20 bg-warning-container text-warning-on-container',
    info: 'border border-info/20 bg-info-container text-info-on-container',
  }
  return (
    <Card className="p-4 sm:p-5">
      <div className="flex items-start justify-between gap-3">
        <p className="text-sm font-semibold text-muted">{label}</p>
        {Icon ? (
          <span className={cx('grid size-10 place-items-center rounded-lg', tones[tone])}>
            <Icon aria-hidden="true" className="size-5" />
          </span>
        ) : null}
      </div>
      <p className="mt-3 text-2xl font-bold tracking-tight tabular-nums text-ink sm:text-3xl">
        {typeof value === 'number' ? <AnimatedNumber value={value} format={format} /> : value}
      </p>
      {hint ? <p className="mt-1 text-sm text-muted">{hint}</p> : null}
    </Card>
  )
}

export function Badge({ tone = 'neutral', icon: Icon, children, className, size = 'default' }) {
  const tones = {
    neutral: 'bg-surface-subtle text-ink',
    brand: 'bg-brand-container text-brand-on-container',
    success: 'bg-success-container text-success-on-container',
    warning: 'bg-warning-container text-warning-on-container',
    danger: 'bg-danger-container text-danger-on-container',
    info: 'bg-info-container text-info-on-container',
    washing: 'bg-status-washing-container text-status-washing-on-container',
    ironing: 'bg-status-ironing-container text-status-ironing-on-container',
  }
  return (
    <span
      className={cx(
        'inline-flex items-center whitespace-nowrap font-semibold',
        size === 'compact'
          ? 'min-h-5 gap-1 rounded-[5px] px-1.5 py-0.5 text-[11px] leading-4'
          : 'min-h-6 gap-1.5 rounded-md px-2 py-0.5 text-xs leading-4',
        tones[tone],
        className,
      )}
    >
      {Icon ? (
        <Icon
          aria-hidden="true"
          strokeWidth={2.25}
          className={size === 'compact' ? 'size-3 shrink-0' : 'size-3.5 shrink-0'}
        />
      ) : null}
      {children}
    </span>
  )
}

const STATUS_TONES = {
  received: 'info',
  washing: 'washing',
  drying: 'warning',
  ironing: 'ironing',
  completed: 'success',
}

const STATUS_ICONS = {
  received: Inbox,
  washing: WashingMachine,
  drying: Wind,
  ironing: Shirt,
  completed: CheckCircle2,
}

export function StatusBadge({ status, size = 'default' }) {
  return (
    <Badge tone={STATUS_TONES[status] ?? 'neutral'} icon={STATUS_ICONS[status]} size={size}>
      {ORDER_STATUS_LABELS[status] ?? status}
    </Badge>
  )
}

const PAYMENT_TONES = { unpaid: 'danger', partial: 'warning', paid: 'success' }
const PAYMENT_LABELS = { unpaid: 'Belum bayar', partial: 'Bayar sebagian', paid: 'Lunas' }

export function PaymentBadge({ status, size = 'default' }) {
  return (
    <Badge tone={PAYMENT_TONES[status] ?? 'neutral'} icon={CreditCard} size={size}>
      {PAYMENT_LABELS[status] ?? status}
    </Badge>
  )
}

export function PaymentMethodLabel({ method }) {
  return PAYMENT_METHOD_LABELS[method] ?? method
}

/* -------------------------------------------------------------------------- */
/* States                                                                     */
/* -------------------------------------------------------------------------- */

export function LoadingState({ label = 'Memuat data…', cards = 3 }) {
  return (
    <div role="status" aria-live="polite" aria-busy="true" className="space-y-3">
      <p className="text-sm font-semibold text-muted">{label}</p>
      {Array.from({ length: cards }, (_, index) => (
        <div
          key={index}
          className={cx(
            'rounded-card border border-line bg-surface p-4',
            index % 2 === 0 ? 'h-24' : 'h-20',
          )}
        >
          <div className="h-4 w-1/3 rounded bg-canvas" />
          <div className="mt-3 h-4 w-2/3 rounded bg-canvas" />
          <div className="mt-3 h-4 w-1/4 rounded bg-canvas" />
        </div>
      ))}
    </div>
  )
}

export function ErrorState({ message = 'Gagal memuat data.', onRetry }) {
  return (
    <Card className="p-6 text-center">
      <AlertCircle aria-hidden="true" className="mx-auto size-10 text-danger" />
      <p role="alert" className="mt-3 font-semibold text-ink">{message}</p>
      {onRetry ? (
        <Button className="mt-4" variant="secondary" icon={RefreshCw} onClick={onRetry}>
          Ulangi
        </Button>
      ) : null}
    </Card>
  )
}

export function EmptyState({ title, description, icon: Icon = Inbox, action }) {
  return (
    <Card className="p-8 text-center">
      <span className="mx-auto grid size-12 place-items-center rounded-xl border border-brand/15 bg-brand-container text-brand-on-container">
        <Icon aria-hidden="true" className="size-6" />
      </span>
      <h2 className="mt-4 text-lg font-bold text-ink">{title}</h2>
      {description ? <p className="mx-auto mt-1 max-w-md text-sm text-muted">{description}</p> : null}
      {action ? <div className="mt-5 flex justify-center">{action}</div> : null}
    </Card>
  )
}

/* -------------------------------------------------------------------------- */
/* Interaction                                                                */
/* -------------------------------------------------------------------------- */

export function SearchBar({ value, onChange, placeholder = 'Cari…', className }) {
  const inputId = useId()

  return (
    <div className={cx('w-full sm:max-w-sm', className)}>
      <label htmlFor={inputId} className="mb-1.5 block text-sm font-semibold text-ink">
        Cari
      </label>
      <div className="relative">
        <Search
          aria-hidden="true"
          className="pointer-events-none absolute left-3 top-1/2 size-5 -translate-y-1/2 text-muted"
        />
        <input
          id={inputId}
          type="search"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          placeholder={placeholder}
          className={cx(fieldClass, 'pl-11')}
        />
      </div>
    </div>
  )
}

export function SegmentedTabs({ tabs, value, onChange, label = 'Pilih bagian' }) {
  const indicatorId = useId()
  return (
    <div role="group" aria-label={label} className="flex gap-1 rounded-xl border border-control bg-canvas p-1">
      {tabs.map((tab) => {
        const active = value === tab.value
        return (
          <button
            key={tab.value}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(tab.value)}
            className={cx(
              'relative min-h-11 flex-1 rounded-lg px-3 text-sm font-semibold transition-colors',
              active ? 'text-brand' : 'text-muted hover:text-ink',
            )}
          >
            {active ? (
              <motion.span
                layoutId={indicatorId}
                className="absolute inset-0 rounded-lg bg-surface shadow-card"
                transition={stateChange}
              />
            ) : null}
            <span className="relative z-10">{tab.label}</span>
          </button>
        )
      })}
    </div>
  )
}

const emptySubscribe = () => () => {}
const getClientSnapshot = () => true
const getServerSnapshot = () => false

export function Modal({ open, onClose, title, children, footer, dismissible = true }) {
  const titleId = useId()
  const dialogRef = useRef(null)
  const restoreRef = useRef(null)
  const onCloseRef = useRef(onClose)
  const dismissibleRef = useRef(dismissible)

  // Portal hanya dirender di klien; snapshot server `false` menjaga hidrasi aman.
  const mounted = useSyncExternalStore(emptySubscribe, getClientSnapshot, getServerSnapshot)

  useEffect(() => {
    onCloseRef.current = onClose
  }, [onClose])

  useEffect(() => {
    dismissibleRef.current = dismissible
  }, [dismissible])

  useEffect(() => {
    if (!open || !mounted) return undefined

    restoreRef.current = document.activeElement
    const dialog = dialogRef.current
    const getFocusable = () =>
      Array.from(
        dialog?.querySelectorAll(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ) ?? [],
      )
    ;(getFocusable()[0] ?? dialog)?.focus()

    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    pauseSmoothScroll()

    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        if (dismissibleRef.current) onCloseRef.current()
        return
      }
      if (event.key !== 'Tab') return

      const focusable = getFocusable()
      if (focusable.length === 0) {
        event.preventDefault()
        dialog?.focus()
        return
      }

      const first = focusable[0]
      const last = focusable[focusable.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      document.body.style.overflow = previousOverflow
      resumeSmoothScroll()
      restoreRef.current?.focus?.()
    }
  }, [open, mounted])

  if (!mounted) return null

  return createPortal(
    <AnimatePresence>
      {open ? (
        <div className="fixed inset-0 z-50 grid place-items-center p-4">
          <motion.button
            type="button"
            tabIndex={-1}
            aria-hidden="true"
            variants={backdropVariants}
            initial="hidden"
            animate="show"
            exit="exit"
            className="absolute inset-0 bg-ink/50"
            onClick={dismissible ? () => onCloseRef.current() : undefined}
          />
          <motion.div
            ref={dialogRef}
            tabIndex={-1}
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            data-lenis-prevent
            variants={modalVariants}
            initial="hidden"
            animate="show"
            exit="exit"
            className="relative z-10 max-h-[calc(100dvh-2rem)] w-full max-w-lg overflow-y-auto rounded-xl border border-line bg-surface p-5 shadow-overlay sm:p-6"
          >
            <div className="mb-4 flex items-start justify-between gap-4">
              <h2 id={titleId} className="text-xl font-bold text-ink">{title}</h2>
              {dismissible ? (
                <IconButton label="Tutup" icon={X} onClick={() => onCloseRef.current()} />
              ) : null}
            </div>
            {children}
            {footer ? <div className="mt-5 flex flex-wrap justify-end gap-2">{footer}</div> : null}
          </motion.div>
        </div>
      ) : null}
    </AnimatePresence>,
    document.body,
  )
}

/* -------------------------------------------------------------------------- */
/* Timeline                                                                   */
/* -------------------------------------------------------------------------- */

export function Timeline({ items }) {
  return (
    <ol className="space-y-0">
      {items.map((item, index) => {
        const isLast = index === items.length - 1
        const Icon = item.done ? Check : Circle
        return (
          <li key={`${item.status}-${index}`} className="relative flex gap-3 pb-5 last:pb-0">
            {!isLast ? (
              <span aria-hidden="true" className="absolute left-[15px] top-8 h-full w-0.5 bg-line" />
            ) : null}
            <span
              className={cx(
                'relative z-10 grid size-8 shrink-0 place-items-center rounded-full border-2',
                item.done
                  ? 'border-success bg-success text-white'
                  : item.active
                    ? 'border-brand bg-brand text-white'
                    : 'border-line bg-surface text-muted',
              )}
            >
              <Icon aria-hidden="true" className="size-4" />
            </span>
            <div className="min-w-0 flex-1 pt-0.5">
              <p className={cx('font-semibold', item.done || item.active ? 'text-ink' : 'text-muted')}>
                {item.label}
              </p>
              {item.time ? <p className="text-sm text-muted">{formatDateTime(item.time)}</p> : null}
              {item.note ? <p className="mt-0.5 text-sm text-muted">{item.note}</p> : null}
            </div>
          </li>
        )
      })}
    </ol>
  )
}

export function KeyValue({ label, value, strong = false }) {
  return (
    <div className="flex items-start justify-between gap-4 py-2">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className={cx('text-right text-sm', strong ? 'font-bold text-ink' : 'text-ink')}>
        {value}
      </dd>
    </div>
  )
}

const STEP_TONES = {
  received: {
    active: 'border-brand/30 bg-brand-container text-brand-on-container ring-brand/15',
    label: 'text-brand-on-container',
  },
  washing: {
    active: 'border-status-washing/30 bg-status-washing-container text-status-washing-on-container ring-status-washing/15',
    label: 'text-status-washing-on-container',
  },
  drying: {
    active: 'border-warning/30 bg-warning-container text-warning-on-container ring-warning/15',
    label: 'text-warning-on-container',
  },
  ironing: {
    active: 'border-status-ironing/30 bg-status-ironing-container text-status-ironing-on-container ring-status-ironing/15',
    label: 'text-status-ironing-on-container',
  },
  completed: {
    active: 'border-success/30 bg-success-container text-success-on-container ring-success/15',
    label: 'text-success-on-container',
  },
}

export function StatusSteps({ current }) {
  const order = ['received', 'washing', 'drying', 'ironing', 'completed']
  const shortLabels = {
    received: 'Diterima',
    washing: 'Dicuci',
    drying: 'Kering',
    ironing: 'Setrika',
    completed: 'Selesai',
  }
  const currentIndex = order.indexOf(current)
  const progress = currentIndex < 0 ? 0 : currentIndex / (order.length - 1)
  return (
    <div className="relative">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute left-[10%] right-[10%] top-4 h-0.5 -translate-y-1/2 overflow-hidden rounded-full bg-line"
      >
        <motion.span
          className="block h-full origin-left rounded-full bg-brand"
          initial={{ scaleX: 0 }}
          animate={{ scaleX: progress }}
          transition={stateChange}
        />
      </div>
      <ol className="relative grid grid-cols-5 gap-1 sm:gap-2" aria-label="Progres pengerjaan">
        {order.map((status, index) => {
          const done = index < currentIndex
          const active = index === currentIndex
          const tone = STEP_TONES[status] ?? STEP_TONES.received
          return (
            <li key={status} className="flex min-w-0 flex-col items-center gap-1 text-center">
              <span
                aria-current={active ? 'step' : undefined}
                className={cx(
                  'grid size-8 place-items-center rounded-full border text-xs font-bold transition-colors',
                  done && 'border-success bg-success text-white',
                  active && `ring-4 ${tone.active}`,
                  !done && !active && 'border-line bg-surface text-muted',
                )}
              >
                {done ? <Check aria-hidden="true" className="size-4" /> : index + 1}
              </span>
              <span
                className={cx(
                  'text-[11px] font-semibold leading-tight sm:text-xs',
                  active ? `font-bold ${tone.label}` : done ? 'text-ink' : 'text-muted',
                )}
              >
                <span className="sm:hidden">{shortLabels[status]}</span>
                <span className="hidden sm:inline">{ORDER_STATUS_LABELS[status]}</span>
              </span>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
