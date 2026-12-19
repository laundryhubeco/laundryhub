import { useState } from 'react'

import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { motion } from 'framer-motion'
import { ClipboardList, Shirt } from 'lucide-react'

import { getCustomerHomeSummary, listServices } from '@/lib/api'
import { useAuth } from '@/lib/auth-context'
import { SERVICE_UNITS } from '@/lib/constants'
import { formatDateTime } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import { stateChange } from '@/lib/motion'
import { SERVICE_UNIT_DOTS } from '@/lib/service-catalog'
import {
  ButtonLink,
  Card,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  PaymentBadge,
  SectionTitle,
  StatusBadge,
  StatusSteps,
} from '@/components/ui'
import {
  ServicePrice,
  ServiceUnitTile,
} from '@/components/service-ui'

const UNIT_FILTER_LABELS = {
  kg: 'Kiloan (kg)',
  pcs: 'Satuan (pcs)',
  pasang: 'Pasang',
}

export function CustomerHome() {
  const { profile } = useAuth()
  const [unitFilter, setUnitFilter] = useState('all')

  const servicesQuery = useQuery({
    queryKey: ['services'],
    queryFn: () => listServices(),
  })
  const ordersQuery = useQuery({
    queryKey: ['orders', 'mine'],
    queryFn: () => getCustomerHomeSummary(),
  })

  const featuredOrder = ordersQuery.data?.order ?? null
  const activeOrder = featuredOrder?.status !== 'completed' ? featuredOrder : null
  const services = servicesQuery.data ?? []
  const availableUnits = SERVICE_UNITS.filter((unit) =>
    services.some((service) => service.unit === unit),
  )
  const activeUnit = availableUnits.includes(unitFilter) ? unitFilter : 'all'
  const visibleServices =
    activeUnit === 'all' ? services : services.filter((service) => service.unit === activeUnit)

  return (
    <>
      <PageHeader
        title={`Halo, ${profile?.full_name?.split(' ')[0] ?? 'pelanggan'}`}
        subtitle="Pantau status pesanan dan lihat layanan laundry yang tersedia."
        action={
          <ButtonLink to="/app/orders" variant="secondary" icon={ClipboardList}>
            Pesanan saya
          </ButtonLink>
        }
      />

      <section className="mb-8">
        <SectionTitle>{activeOrder ? 'Pesanan aktif' : 'Pesanan terakhir'}</SectionTitle>
        {ordersQuery.isLoading ? (
          <LoadingState label="Memuat pesanan terakhir..." cards={1} />
        ) : ordersQuery.isError ? (
          <ErrorState
            message="Gagal memuat pesanan terakhir. Periksa koneksi lalu coba lagi."
            onRetry={() => ordersQuery.refetch()}
          />
        ) : !featuredOrder ? (
          <EmptyState
            icon={ClipboardList}
            title="Belum ada pesanan"
            description="Silakan serahkan pakaian Anda ke karyawan di lokasi laundry untuk membuat pesanan."
          />
        ) : (
          <div>
            <Card className="p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex min-w-0 items-start gap-3">
                  <span
                    aria-hidden="true"
                    className="grid size-10 shrink-0 place-items-center rounded-lg border border-brand/15 bg-brand-container text-brand-on-container"
                  >
                    <ClipboardList className="size-5" />
                  </span>
                  <div className="min-w-0">
                    <p className="break-all font-mono text-base font-semibold text-ink sm:text-lg">
                      {featuredOrder.orderCode}
                    </p>
                    <p className="mt-1 text-sm text-muted">
                      Diterima {formatDateTime(featuredOrder.receivedAt)}
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <StatusBadge status={featuredOrder.status} size="compact" />
                  <PaymentBadge status={featuredOrder.paymentStatus} size="compact" />
                </div>
              </div>
              <div className="mt-4 border-t border-line pt-4">
                <StatusSteps current={featuredOrder.status} />
              </div>
              <div className="mt-4 flex flex-col gap-3 border-t border-line pt-4 sm:flex-row sm:items-end sm:justify-between">
                <div>
                  {featuredOrder.estimatedCompletedAt ? (
                    <p className="text-sm text-muted">
                      Estimasi selesai {formatDateTime(featuredOrder.estimatedCompletedAt)}
                    </p>
                  ) : null}
                  <p className="mt-1 text-lg font-bold tabular-nums text-ink">
                    {formatRupiah(featuredOrder.totalAmount)}
                  </p>
                </div>
                <Link
                  to="/app/orders/$orderId"
                  params={{ orderId: featuredOrder.id }}
                  className="inline-flex min-h-11 items-center justify-center rounded-lg border border-control px-4 text-sm font-semibold text-brand hover:border-brand hover:bg-brand-container hover:text-brand-on-container active:bg-brand-container"
                >
                  Lihat detail
                </Link>
              </div>
            </Card>
          </div>
        )}
      </section>

      <section aria-labelledby="customer-services-heading">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h2 id="customer-services-heading" className="text-lg font-bold text-ink">
              Layanan laundry
            </h2>
            <p className="mt-1 text-sm text-muted">
              {servicesQuery.isSuccess
                ? services.length === 0
                  ? 'Belum ada layanan aktif'
                  : activeUnit === 'all'
                    ? `${services.length} layanan aktif tersedia`
                    : `${visibleServices.length} dari ${services.length} layanan aktif tersedia`
                : 'Daftar tarif layanan yang dapat dipesan'}
            </p>
          </div>
          {servicesQuery.isSuccess && visibleServices.length > 0 && availableUnits.length > 1 ? (
            <div role="group" aria-label="Filter satuan layanan" className="flex flex-wrap gap-2">
              {['all', ...availableUnits].map((unit) => {
                const active = activeUnit === unit
                const count =
                  unit === 'all'
                    ? services.length
                    : services.filter((service) => service.unit === unit).length
                return (
                  <button
                    key={unit}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setUnitFilter(unit)}
                    className={`relative inline-flex min-h-11 items-center gap-1.5 overflow-hidden rounded-lg border px-3 text-sm font-semibold transition-colors ${
                      active
                        ? 'border-brand/30 text-brand-on-container'
                        : 'border-line bg-surface text-muted hover:border-control hover:text-ink'
                    }`}
                  >
                    {active ? (
                      <motion.span
                        layoutId="customer-unit-filter-indicator"
                        aria-hidden="true"
                        className="absolute inset-px rounded-[7px] bg-brand-container"
                        transition={stateChange}
                      />
                    ) : null}
                    <span className="relative z-10 inline-flex items-center gap-1.5">
                      {unit !== 'all' ? (
                        <span
                          aria-hidden="true"
                          className={`size-2 rounded-full ${SERVICE_UNIT_DOTS[unit] ?? 'bg-brand'}`}
                        />
                      ) : null}
                      {unit === 'all' ? 'Semua' : (UNIT_FILTER_LABELS[unit] ?? unit)}
                      <span
                        className={`rounded-md px-1.5 py-0.5 text-xs tabular-nums ${
                          active
                            ? 'bg-surface/70 text-brand-on-container'
                            : 'bg-surface-subtle text-muted'
                        }`}
                      >
                        {count}
                      </span>
                    </span>
                  </button>
                )
              })}
            </div>
          ) : null}
        </div>

        {servicesQuery.isLoading ? (
          <LoadingState label="Memuat daftar layanan..." cards={2} />
        ) : servicesQuery.isError ? (
          <ErrorState
            message="Gagal memuat daftar layanan. Periksa koneksi lalu coba lagi."
            onRetry={() => servicesQuery.refetch()}
          />
        ) : services.length === 0 ? (
          <EmptyState
            icon={Shirt}
            title="Belum ada layanan tersedia"
            description="Layanan laundry belum tersedia untuk dipesan. Silakan tanyakan ke karyawan di lokasi."
          />
        ) : (
          <ul
            aria-label="Daftar layanan laundry"
            className="grid gap-3 sm:grid-cols-2"
          >
            {visibleServices.map((service) => (
              <li key={service.id} className="h-full">
                <Card className="flex h-full flex-col p-4 sm:p-5">
                  <div className="flex items-start gap-3">
                    <ServiceUnitTile unit={service.unit} size="lg" />
                    <div className="min-w-0 flex-1">
                      <h3 className="break-words text-base font-bold text-ink">{service.name}</h3>
                      <p className="mt-1 line-clamp-2 text-sm leading-5 text-muted">
                        {service.description || 'Keterangan layanan belum tersedia.'}
                      </p>
                    </div>
                  </div>
                  <div className="mt-auto pt-4">
                    <div className="flex flex-wrap items-end justify-between gap-2 border-t border-line pt-3">
                      <p className="text-xs font-medium text-muted">Tarif layanan</p>
                      <ServicePrice price={service.price} unit={service.unit} size="lg" />
                    </div>
                  </div>
                </Card>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  )
}
