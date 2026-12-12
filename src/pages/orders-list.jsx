import { useEffect, useMemo, useRef, useState } from 'react'

import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { addMonths, eachDayOfInterval, endOfMonth, endOfWeek, format as formatCalendarDate, isSameDay, isSameMonth, startOfMonth, startOfWeek, subMonths } from 'date-fns'
import { Check, ChevronDown, ChevronLeft, ChevronRight, PackageSearch, Plus, X } from 'lucide-react'

import { listOrders } from '@/lib/api'
import { useAuth } from '@/lib/auth-context'
import { ORDER_STATUSES, ORDER_STATUS_LABELS } from '@/lib/constants'
import { formatDate, formatDateTime } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import { popVariants, rowVariant, spring, stagger } from '@/lib/motion'
import {
  Button,
  ButtonLink,
  Card,
  EmptyState,
  ErrorState,
  Field,
  LoadingState,
  PageHeader,
  PaymentBadge,
  SearchBar,
  SectionTitle,
  StatusBadge,
} from '@/components/ui'

const EMPTY_FILTERS = { status: '', search: '', fromDate: '', toDate: '' }
const PAGE_SIZE = 8

export function OrdersList() {
  const { profile } = useAuth()
  const isOwner = profile?.role === 'owner'
  const isEmployee = profile?.role === 'employee'
  const isStaff = isOwner || isEmployee
  const [filters, setFilters] = useState(EMPTY_FILTERS)
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [currentPage, setCurrentPage] = useState(1)
  const [inProgressPage, setInProgressPage] = useState(1)
  const [completedPage, setCompletedPage] = useState(1)

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedSearch(filters.search), 350)
    return () => clearTimeout(timer)
  }, [filters.search])

  const activeFilters = useMemo(() => {
    if (!isStaff) return undefined
    const result = {}
    if (filters.status) result.status = filters.status
    if (debouncedSearch.trim()) result.search = debouncedSearch.trim()
    if (filters.fromDate) result.fromDate = filters.fromDate
    if (filters.toDate) result.toDate = filters.toDate
    return result
  }, [isStaff, filters.status, filters.fromDate, filters.toDate, debouncedSearch])

  const useOwnerGroupedView = isOwner && !filters.status

  const ordersQuery = useQuery({
    queryKey: ['orders', isStaff ? 'all' : 'mine', activeFilters, currentPage],
    queryFn: () =>
      listOrders({
        data: {
          ...activeFilters,
          page: currentPage,
          pageSize: PAGE_SIZE,
        },
      }),
    enabled: !useOwnerGroupedView,
    placeholderData: (previousData) => previousData,
  })

  const orders = ordersQuery.data?.items ?? []
  const totalOrders = ordersQuery.data?.total ?? 0
  const hasActiveFilter =
    Boolean(filters.status) ||
    Boolean(debouncedSearch) ||
    Boolean(filters.fromDate) ||
    Boolean(filters.toDate)

  const totalPages = Math.max(1, Math.ceil(totalOrders / PAGE_SIZE))
  const safePage = Math.min(currentPage, totalPages)

  // Sinkronkan halaman saat jumlah total menyusut (mis. setelah filter/refresh)
  // tanpa effect: pola "adjust state during render" yang direkomendasikan React.
  const [renderedTotalPages, setRenderedTotalPages] = useState(totalPages)
  if (totalPages !== renderedTotalPages) {
    setRenderedTotalPages(totalPages)
    if (currentPage > totalPages) setCurrentPage(totalPages)
  }

  const setFilter = (key) => (valueOrEvent) => {
    setCurrentPage(1)
    setInProgressPage(1)
    setCompletedPage(1)
    const value = typeof valueOrEvent === 'string' ? valueOrEvent : valueOrEvent.target.value
    setFilters((current) => ({ ...current, [key]: value }))
  }

  const resetFilters = () => {
    setFilters(EMPTY_FILTERS)
    setDebouncedSearch('')
    setCurrentPage(1)
    setInProgressPage(1)
    setCompletedPage(1)
  }

  return (
    <>
      <PageHeader
        title={isOwner ? 'Semua Pesanan' : isStaff ? 'Daftar pesanan' : 'Pesanan saya'}
        subtitle={
          isOwner
            ? 'Pantau dan telusuri seluruh pesanan dari pelanggan dan karyawan.'
            : isEmployee
              ? 'Cari dan kelola seluruh pesanan laundry.'
              : 'Pantau status dan pembayaran pesanan Anda.'
        }
        action={
          isEmployee ? (
            <ButtonLink to="/app/orders/new" icon={Plus}>
              Buat pesanan
            </ButtonLink>
          ) : null
        }
      />

      {isStaff ? (
        <Card className="mb-6 p-4 sm:p-5">
          <div className="flex flex-col gap-4">
            <div className="flex flex-col gap-3 border-b border-line pb-4 md:flex-row md:items-end">
              <SearchBar
                value={filters.search}
                onChange={setFilter('search')}
                placeholder="Cari nomor pesanan, nama, atau telepon..."
                className="md:max-w-none md:flex-1"
              />
              <div className="flex items-center justify-between gap-3 md:pb-0.5">
                <span className="text-xs text-muted">
                  {hasActiveFilter ? 'Filter aktif' : 'Gunakan filter untuk mempersempit hasil'}
                </span>
                {hasActiveFilter ? (
                  <Button variant="ghost" icon={X} onClick={resetFilters} className="shrink-0">
                    Reset filter
                  </Button>
                ) : null}
              </div>
            </div>
            <div className="grid gap-4 sm:grid-cols-3">
              <Field label="Status pengerjaan" htmlFor="filter-status">
                <StatusFilter
                  id="filter-status"
                  value={filters.status}
                  onChange={setFilter('status')}
                  placeholder="Semua status"
                  options={ORDER_STATUSES.map((status) => ({
                    value: status,
                    label: ORDER_STATUS_LABELS[status],
                  }))}
                />
              </Field>
              <Field label="Dari tanggal" htmlFor="filter-from">
                <DateFilter id="filter-from" value={filters.fromDate} onChange={setFilter('fromDate')} />
              </Field>
              <Field label="Sampai tanggal" htmlFor="filter-to">
                <DateFilter id="filter-to" value={filters.toDate} onChange={setFilter('toDate')} />
              </Field>
            </div>
          </div>
        </Card>
      ) : null}

      {useOwnerGroupedView ? (
        <OwnerOrdersView
          filters={activeFilters}
          hasActiveFilter={hasActiveFilter}
          onResetFilters={resetFilters}
          inProgressPage={inProgressPage}
          completedPage={completedPage}
          onInProgressPageChange={setInProgressPage}
          onCompletedPageChange={setCompletedPage}
        />
      ) : (
        <>
          <div className="mb-3 flex items-center justify-between gap-3">
            <p aria-live="polite" aria-busy={ordersQuery.isFetching || undefined} className="text-sm font-semibold text-muted">
              {ordersQuery.isLoading
                ? 'Memuat...'
                : ordersQuery.isFetching
                  ? `${totalOrders} pesanan · Memperbarui...`
                  : `${totalOrders} pesanan`}
            </p>
          </div>

          {ordersQuery.isLoading ? (
            <LoadingState label="Memuat daftar pesanan..." />
          ) : ordersQuery.isError ? (
            <ErrorState message="Gagal memuat daftar pesanan." onRetry={() => ordersQuery.refetch()} />
          ) : totalOrders === 0 ? (
            <EmptyState
              icon={PackageSearch}
              title={hasActiveFilter ? 'Pesanan tidak ditemukan' : 'Belum ada pesanan'}
              description={
                hasActiveFilter
                  ? 'Coba ubah kata kunci atau filter pencarian.'
                  : isOwner
                    ? 'Belum ada pesanan yang tercatat.'
                    : isEmployee
                      ? 'Buat pesanan walk-in pertama untuk mulai mencatat transaksi.'
                      : 'Belum ada pesanan atas nama Anda.'
              }
              action={
                hasActiveFilter ? (
                  <Button variant="secondary" onClick={resetFilters}>Reset filter</Button>
                ) : isEmployee ? (
                  <ButtonLink to="/app/orders/new" icon={Plus}>Buat pesanan</ButtonLink>
                ) : null
              }
            />
          ) : (
            <div className={ordersQuery.isFetching ? 'opacity-60 transition-opacity' : undefined} aria-busy={ordersQuery.isFetching || undefined}>
              {isStaff ? (
                <OrdersDataView orders={orders} showCustomer />
              ) : (
                <motion.div variants={stagger(0.05)} initial="hidden" animate="show" className="space-y-3">
                  {orders.map((order) => (
                    <motion.div key={order.id} variants={rowVariant} whileHover={{ y: -2 }} transition={{ duration: 0.18 }}>
                      <OrderCard order={order} showCustomer={false} />
                    </motion.div>
                  ))}
                </motion.div>
              )}
            </div>
          )}

          {!ordersQuery.isLoading && !ordersQuery.isError && totalOrders > PAGE_SIZE ? (
            <Pagination
              page={safePage}
              totalPages={totalPages}
              total={totalOrders}
              pageSize={PAGE_SIZE}
              loading={ordersQuery.isFetching}
              onPageChange={setCurrentPage}
              scope="all-orders"
            />
          ) : null}
        </>
      )}
    </>
  )
}

function OwnerOrdersView({
  filters,
  hasActiveFilter,
  onResetFilters,
  inProgressPage,
  completedPage,
  onInProgressPageChange,
  onCompletedPageChange,
}) {
  const inProgressQuery = useQuery({
    queryKey: ['orders', 'owner-group', 'in_progress', filters, inProgressPage],
    queryFn: () =>
      listOrders({
        data: {
          ...filters,
          statusGroup: 'in_progress',
          page: inProgressPage,
          pageSize: PAGE_SIZE,
        },
      }),
    placeholderData: (previousData) => previousData,
  })

  const completedQuery = useQuery({
    queryKey: ['orders', 'owner-group', 'completed', filters, completedPage],
    queryFn: () =>
      listOrders({
        data: {
          ...filters,
          statusGroup: 'completed',
          page: completedPage,
          pageSize: PAGE_SIZE,
        },
      }),
    placeholderData: (previousData) => previousData,
  })

  return (
    <div className="space-y-8">
      <OwnerOrdersSection
        id="owner-orders-in-progress"
        title="Diproses"
        query={inProgressQuery}
        page={inProgressPage}
        onPageChange={onInProgressPageChange}
        emptyMessage={
          hasActiveFilter
            ? 'Tidak ada pesanan diproses yang cocok dengan filter.'
            : 'Tidak ada pesanan yang sedang diproses.'
        }
        hasActiveFilter={hasActiveFilter}
        onResetFilters={onResetFilters}
      />
      <OwnerOrdersSection
        id="owner-orders-completed"
        title="Selesai"
        query={completedQuery}
        page={completedPage}
        onPageChange={onCompletedPageChange}
        emptyMessage={
          hasActiveFilter
            ? 'Tidak ada pesanan selesai yang cocok dengan filter.'
            : 'Belum ada pesanan selesai.'
        }
        hasActiveFilter={hasActiveFilter}
        onResetFilters={onResetFilters}
      />
    </div>
  )
}

function OwnerOrdersSection({
  id,
  title,
  query,
  page,
  onPageChange,
  emptyMessage,
  hasActiveFilter,
  onResetFilters,
}) {
  const orders = query.data?.items ?? []
  const total = query.data?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const safePage = Math.min(page, totalPages)

  useEffect(() => {
    if (!query.isPlaceholderData && total > 0 && page > totalPages) {
      onPageChange(totalPages)
    }
  }, [query.isPlaceholderData, total, page, totalPages, onPageChange])

  return (
    <section aria-labelledby={id}>
      <SectionTitle
        action={
          !query.isLoading && !query.isError ? (
            <span className="text-sm font-semibold tabular-nums text-muted">
              {total} pesanan
            </span>
          ) : null
        }
      >
        <span id={id}>{title}</span>
      </SectionTitle>

      {query.isLoading ? (
        <LoadingState label={`Memuat pesanan ${title.toLowerCase()}...`} cards={2} />
      ) : query.isError ? (
        <ErrorState message={`Gagal memuat pesanan ${title.toLowerCase()}.`} onRetry={() => query.refetch()} />
      ) : total === 0 ? (
        <div className="rounded-lg border border-line bg-canvas p-4 text-center text-sm text-muted">
          <p>{emptyMessage}</p>
          {hasActiveFilter ? (
            <Button variant="ghost" className="mt-2" onClick={onResetFilters}>
              Reset filter
            </Button>
          ) : null}
        </div>
      ) : (
        <div className={query.isFetching ? 'opacity-60 transition-opacity' : undefined} aria-busy={query.isFetching || undefined}>
          <OrdersDataView orders={orders} showCustomer />
          {total > PAGE_SIZE ? (
            <Pagination
              page={safePage}
              totalPages={totalPages}
              total={total}
              pageSize={PAGE_SIZE}
              loading={query.isFetching}
              onPageChange={onPageChange}
              scope={id}
              label={title.toLowerCase()}
            />
          ) : null}
        </div>
      )}
    </section>
  )
}

function OrdersDataView({ orders, showCustomer }) {
  return (
    <Card className="overflow-hidden">
      <div className="hidden overflow-x-auto lg:block">
        <table className="w-full min-w-[760px] text-left">
          <thead className="border-b border-line bg-surface-subtle">
            <tr>
              <TableHeader>Nomor pesanan</TableHeader>
              <TableHeader>Pelanggan</TableHeader>
              <TableHeader>Tanggal dibuat</TableHeader>
              <TableHeader>Estimasi selesai</TableHeader>
              <TableHeader>Status</TableHeader>
              <TableHeader>Pembayaran</TableHeader>
              <TableHeader align="right">Total</TableHeader>
            </tr>
          </thead>
          <motion.tbody variants={stagger(0.035)} initial="hidden" animate="show" className="divide-y divide-line">
            {orders.map((order) => (
              <OrderTableRow key={order.id} order={order} showCustomer={showCustomer} />
            ))}
          </motion.tbody>
        </table>
      </div>

      <motion.div variants={stagger(0.035)} initial="hidden" animate="show" className="divide-y divide-line lg:hidden">
        {orders.map((order) => (
          <motion.div key={order.id} variants={rowVariant}>
            <OrderMobileCard order={order} showCustomer={showCustomer} />
          </motion.div>
        ))}
      </motion.div>
    </Card>
  )
}

function TableHeader({ children, align = 'left' }) {
  return (
    <th scope="col" className={`whitespace-nowrap px-4 py-3 ${align === 'right' ? 'text-right' : 'text-left'} text-xs font-bold uppercase tracking-wide text-muted`}>
      {children}
    </th>
  )
}

function OrderTableRow({ order, showCustomer }) {
  return (
    <motion.tr variants={rowVariant} className="transition-colors hover:bg-canvas">
      <td className="px-4 py-4">
        <Link to="/app/orders/$orderId" params={{ orderId: order.id }} className="font-mono text-xs font-semibold text-brand hover:underline">
          {order.orderCode}
        </Link>
      </td>
      <td className="px-4 py-4 text-sm font-semibold text-ink">{showCustomer ? order.customerName ?? 'Pelanggan' : 'Pesanan saya'}</td>
      <td className="whitespace-nowrap px-4 py-4 text-sm text-muted">{formatDateTime(order.receivedAt)}</td>
      <td className="whitespace-nowrap px-4 py-4 text-sm text-muted">{formatOptionalDate(order.estimatedCompletedAt)}</td>
      <td className="whitespace-nowrap px-4 py-4"><StatusBadge status={order.status} size="compact" /></td>
      <td className="whitespace-nowrap px-4 py-4"><PaymentBadge status={order.paymentStatus} size="compact" /></td>
      <td className="whitespace-nowrap px-4 py-4 text-right text-sm font-semibold tabular-nums text-ink">{formatRupiah(order.totalAmount)}</td>
    </motion.tr>
  )
}

function OrderMobileCard({ order, showCustomer }) {
  return (
    <Link to="/app/orders/$orderId" params={{ orderId: order.id }} className="block p-5 transition-colors hover:bg-canvas active:bg-surface-subtle">
      <div className="flex items-center justify-between gap-3">
        <span className="font-mono text-xs font-semibold text-ink">{order.orderCode}</span>
        <StatusBadge status={order.status} size="compact" />
      </div>
      <div className="mt-3 flex items-end justify-between gap-3">
        <div className="min-w-0">
          <h2 className="truncate text-base font-bold text-ink">{showCustomer ? order.customerName ?? 'Pelanggan' : 'Pesanan saya'}</h2>
          <p className="mt-1 text-xs text-muted">Dibuat {formatDateTime(order.receivedAt)}</p>
        </div>
        <span className="shrink-0 text-base font-bold tabular-nums text-ink">{formatRupiah(order.totalAmount)}</span>
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
        <span className="text-xs text-muted">Estimasi {formatOptionalDate(order.estimatedCompletedAt)}</span>
        <PaymentBadge status={order.paymentStatus} size="compact" />
      </div>
    </Link>
  )
}

function OrderCard({ order, showCustomer }) {
  return <Card className="p-4"><OrderMobileCard order={order} showCustomer={showCustomer} /></Card>
}

function getPageItems(page, totalPages) {
  const count = Math.min(3, totalPages)
  const start = Math.min(Math.max(1, page - 1), totalPages - count + 1)
  return Array.from({ length: count }, (_, index) => start + index)
}

const PAGE_CONTROL =
  'grid size-11 shrink-0 place-items-center rounded-lg text-muted transition-colors hover:bg-surface hover:text-ink disabled:cursor-not-allowed disabled:text-muted/40 disabled:hover:bg-transparent disabled:hover:text-muted/40 lg:size-9'

function Pagination({ page, totalPages, total, pageSize, loading, onPageChange, scope = 'orders', label = 'pesanan' }) {
  const reduceMotion = useReducedMotion()
  const items = getPageItems(page, totalPages)
  const firstItem = (page - 1) * pageSize + 1
  const lastItem = Math.min(page * pageSize, total)

  const changePage = (nextPage) => {
    if (nextPage !== page) onPageChange(nextPage)
  }

  return (
    <footer className="mt-5 flex flex-col gap-3 border-t border-line pt-4 md:flex-row md:items-center md:justify-between">
      <p aria-live="polite" className="flex items-center gap-2 text-sm text-muted">
        {loading ? (
          <span
            aria-hidden="true"
            className="size-3.5 animate-spin rounded-full border-2 border-brand/25 border-t-brand"
          />
        ) : null}
        <span>
          Menampilkan{' '}
          <span className="font-semibold tabular-nums text-ink">
            {firstItem}–{lastItem}
          </span>{' '}
          dari <span className="font-semibold tabular-nums text-ink">{total}</span> pesanan
        </span>
      </p>

      <nav
        aria-label={`Navigasi halaman ${label}`}
        className="inline-flex items-center gap-0.5 self-start rounded-[10px] border border-line bg-canvas p-1 md:self-auto"
      >
        <button
          type="button"
          aria-label="Halaman sebelumnya"
          title="Halaman sebelumnya"
          onClick={() => changePage(page - 1)}
          disabled={loading || page <= 1}
          className={PAGE_CONTROL}
        >
          <ChevronLeft aria-hidden="true" className="size-4" />
        </button>

        <div className="hidden items-center gap-0.5 sm:flex">
          {items.map((item) => (
            <button
              key={item}
              type="button"
              aria-label={`Halaman ${item}`}
              aria-current={item === page ? 'page' : undefined}
              onClick={() => changePage(item)}
              disabled={loading}
              className={`relative grid size-11 place-items-center rounded-lg text-sm font-semibold tabular-nums transition-colors disabled:cursor-not-allowed lg:size-9 ${
                item === page
                  ? 'text-brand-on-container'
                  : 'text-muted hover:bg-surface hover:text-ink'
              }`}
            >
              {item === page ? (
                <motion.span
                  layoutId={`pagination-active-${scope}`}
                  aria-hidden="true"
                  className="absolute inset-0 rounded-lg bg-brand-container shadow-[inset_0_1px_0_rgba(255,255,255,0.55)]"
                  transition={reduceMotion ? { duration: 0 } : spring}
                />
              ) : null}
              <span className="relative z-10">{item}</span>
            </button>
          ))}
        </div>

        <span className="grid h-11 min-w-16 place-items-center px-2 text-sm font-semibold tabular-nums text-ink sm:hidden">
          <span className="sr-only">Halaman </span>
          {page} / {totalPages}
        </span>

        <button
          type="button"
          aria-label="Halaman berikutnya"
          title="Halaman berikutnya"
          onClick={() => changePage(page + 1)}
          disabled={loading || page >= totalPages}
          className={PAGE_CONTROL}
        >
          <ChevronRight aria-hidden="true" className="size-4" />
        </button>
      </nav>
    </footer>
  )
}

function formatOptionalDate(value) {
  return value ? formatDate(value) : 'Belum ditentukan'
}

function StatusFilter({ id, value, onChange, placeholder, options }) {
  return (
    <FilterPopover id={id} label={value ? options.find((option) => option.value === value)?.label : placeholder}>
      {({ close }) => (
        <div role="menu" aria-labelledby={id} className="p-1">
          <button type="button" role="menuitemradio" aria-checked={!value} onClick={() => { onChange({ target: { value: '' } }); close() }} className="flex min-h-11 w-full items-center justify-between rounded-lg px-3 text-left text-sm text-ink hover:bg-canvas">
            Semua status
            {!value ? <Check aria-hidden="true" className="size-4 text-brand" /> : null}
          </button>
          {options.map((option) => (
            <button key={option.value} type="button" role="menuitemradio" aria-checked={value === option.value} onClick={() => { onChange({ target: { value: option.value } }); close() }} className="flex min-h-11 w-full items-center justify-between rounded-lg px-3 text-left text-sm text-ink hover:bg-canvas">
              {option.label}
              {value === option.value ? <Check aria-hidden="true" className="size-4 text-brand" /> : null}
            </button>
          ))}
        </div>
      )}
    </FilterPopover>
  )
}

function DateFilter({ id, value, onChange }) {
  const selectedDate = value ? new Date(`${value}T00:00:00`) : null
  const selectedLabel = selectedDate
    ? new Intl.DateTimeFormat('id-ID', { day: 'numeric', month: 'short', year: 'numeric' }).format(selectedDate)
    : 'Pilih tanggal'

  return (
    <FilterPopover id={id} label={selectedLabel} align="right" fitContent>
      {({ close }) => <Calendar value={value} onChange={(nextValue) => { onChange({ target: { value: nextValue } }); close() }} onClear={() => { onChange({ target: { value: '' } }); close() }} />}
    </FilterPopover>
  )
}

function FilterPopover({ id, label, children, align = 'left', fitContent = false }) {
  const [open, setOpen] = useState(false)
  const containerRef = useRef(null)
  const close = () => setOpen(false)

  useEffect(() => {
    if (!open) return undefined
    const handlePointerDown = (event) => {
      if (!containerRef.current?.contains(event.target)) close()
    }
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') close()
    }
    document.addEventListener('pointerdown', handlePointerDown)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [open])

  return (
    <div ref={containerRef} className="relative">
      <button id={id} type="button" aria-haspopup={fitContent ? 'dialog' : 'menu'} aria-expanded={open} onClick={() => setOpen((current) => !current)} className="flex min-h-12 w-full items-center justify-between gap-3 rounded-lg border border-control bg-surface-subtle px-3 text-left text-sm text-ink transition-[border-color,box-shadow] hover:border-brand focus:border-brand focus:ring-3 focus:ring-brand/20">
        <span className={label.startsWith('Pilih') || label === 'Semua status' ? 'text-muted' : 'text-ink'}>{label}</span>
        <ChevronDown aria-hidden="true" className={`size-4 shrink-0 text-muted transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      <AnimatePresence>
        {open ? (
          <motion.div
            role={fitContent ? 'dialog' : 'menu'}
            variants={popVariants}
            initial="hidden"
            animate="show"
            exit="exit"
            className={`absolute top-full z-30 mt-2 ${fitContent ? 'w-auto min-w-0 max-w-[calc(100vw-2rem)]' : 'w-full min-w-56'} rounded-xl border border-line bg-surface p-1.5 shadow-overlay ${align === 'right' ? 'left-0 sm:left-auto sm:right-0' : 'left-0'}`}
          >
            {children({ close })}
          </motion.div>
        ) : null}
      </AnimatePresence>
    </div>
  )
}

function Calendar({ value, onChange, onClear }) {
  const [viewDate, setViewDate] = useState(() => value ? new Date(`${value}T00:00:00`) : new Date())
  const monthStart = startOfMonth(viewDate)
  const days = eachDayOfInterval({ start: startOfWeek(monthStart), end: endOfWeek(endOfMonth(viewDate)) })
  const weekdays = ['Min', 'Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab']

  return (
    <div className="w-[min(18rem,calc(100vw-3rem))] p-1">
      <div className="flex items-center justify-between gap-2 px-1 pb-3">
        <button type="button" aria-label="Bulan sebelumnya" onClick={() => setViewDate((date) => subMonths(date, 1))} className="grid size-10 place-items-center rounded-lg text-muted hover:bg-canvas hover:text-ink">
          <ChevronLeft aria-hidden="true" className="size-4" />
        </button>
        <p className="text-sm font-bold capitalize text-ink">{new Intl.DateTimeFormat('id-ID', { month: 'long', year: 'numeric' }).format(viewDate)}</p>
        <button type="button" aria-label="Bulan berikutnya" onClick={() => setViewDate((date) => addMonths(date, 1))} className="grid size-10 place-items-center rounded-lg text-muted hover:bg-canvas hover:text-ink">
          <ChevronRight aria-hidden="true" className="size-4" />
        </button>
      </div>
      <div className="grid grid-cols-7 gap-1 text-center">
        {weekdays.map((day) => <span key={day} className="py-1 text-[11px] font-semibold text-muted">{day}</span>)}
        {days.map((day) => {
          const dayValue = formatCalendarDate(day, 'yyyy-MM-dd')
          const selected = value === dayValue
          return (
            <button key={dayValue} type="button" aria-label={new Intl.DateTimeFormat('id-ID', { dateStyle: 'full' }).format(day)} aria-pressed={selected} onClick={() => onChange(dayValue)} className={`grid size-9 place-items-center rounded-lg text-xs transition-colors ${!isSameMonth(day, monthStart) ? 'text-muted' : 'text-ink'} ${selected ? 'bg-brand font-bold text-white' : 'hover:bg-brand-container hover:text-brand-on-container'} ${isSameDay(day, new Date()) && !selected ? 'ring-1 ring-brand' : ''}`}>
              {formatCalendarDate(day, 'd')}
            </button>
          )
        })}
      </div>
      <button type="button" onClick={onClear} className="mt-3 min-h-11 w-full rounded-lg border border-line text-sm font-semibold text-muted hover:bg-canvas hover:text-ink">
        Hapus tanggal
      </button>
    </div>
  )
}
