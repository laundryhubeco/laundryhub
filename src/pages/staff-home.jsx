import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { ClipboardList, PackageCheck, Plus, Truck } from 'lucide-react'

import { getStaffHomeSummary } from '@/lib/api'
import { useAuth } from '@/lib/auth-context'
import { formatDateTime } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import {
  ButtonLink,
  Card,
  EmptyState,
  ErrorState,
  PageHeader,
  SectionTitle,
  StatCard,
  StatusBadge,
} from '@/components/ui'

import { ForecastCard } from '@/components/forecast-card'

export function StaffHome() {
  const { profile } = useAuth()
  const ordersQuery = useQuery({
    queryKey: ['orders', 'staff-home-summary'],
    queryFn: () => getStaffHomeSummary(),
  })

  const orders = ordersQuery.data?.recent ?? []

  return (
    <>
      <PageHeader
        title={`Selamat datang, ${profile?.full_name?.split(' ')[0] ?? 'karyawan'}`}
        subtitle="Ringkasan pesanan yang perlu ditangani hari ini."
        action={
          <ButtonLink to="/app/orders/new" icon={Plus}>
            Buat pesanan
          </ButtonLink>
        }
      />

      <div className="mb-6">
        <ForecastCard compact />
      </div>

      {ordersQuery.isError ? (
        <ErrorState
          message="Ringkasan dan pesanan terbaru gagal dimuat. Coba muat ulang."
          onRetry={() => ordersQuery.refetch()}
        />
      ) : (
        <>
          <CountsSection counts={ordersQuery.data?.counts} />

          <section>
            <SectionTitle
              action={
                <Link
                  to="/app/orders"
                  className="inline-flex min-h-11 items-center rounded-lg px-2 text-sm font-semibold text-brand hover:bg-brand-container hover:text-brand-on-container active:bg-brand-container"
                >
                  Lihat semua pesanan
                </Link>
              }
            >
              Pesanan terbaru
            </SectionTitle>

            {!ordersQuery.data ? (
              <OrderListSkeleton />
            ) : orders.length === 0 ? (
              <EmptyState
                icon={ClipboardList}
                title="Belum ada pesanan"
                description="Mulai dengan membuat pesanan walk-in pertama."
                action={
                  <ButtonLink to="/app/orders/new" icon={Plus}>
                    Buat pesanan
                  </ButtonLink>
                }
              />
            ) : (
              <div className="space-y-3">
                {orders.map((order) => (
                  <div key={order.id}>
                    <Link
                      to="/app/orders/$orderId"
                      params={{ orderId: order.id }}
                      className="block rounded-card focus-visible:outline-offset-4"
                    >
                      <Card className="p-4 transition-colors hover:border-brand/40">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="min-w-0">
                            <p className="break-all font-mono text-sm font-semibold text-ink">{order.orderCode}</p>
                            <p className="text-sm text-muted">
                              {order.customerName ?? 'Pelanggan'} · {formatDateTime(order.receivedAt)}
                            </p>
                          </div>
                          <StatusBadge status={order.status} size="compact" />
                        </div>
                        <p className="mt-3 text-right text-base font-bold tabular-nums text-ink">
                          {formatRupiah(order.totalAmount)}
                        </p>
                      </Card>
                    </Link>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </>
  )
}

function CountsSection({ counts }) {
  if (!counts) {
    return (
      <>
        <p role="status" className="sr-only">
          Memuat ringkasan pesanan...
        </p>
        <section
          aria-busy="true"
          className="mb-8 grid gap-4 sm:grid-cols-2 md:grid-cols-3"
        >
          {[0, 1, 2].map((index) => (
            <Card key={index} className="p-4 sm:p-5" aria-hidden="true">
              <div className="flex items-start justify-between gap-3">
                <span className="h-5 w-28 rounded bg-surface-subtle" />
                <span className="size-10 shrink-0 rounded-lg bg-surface-subtle" />
              </div>
              <span className="mt-3 block h-8 w-20 rounded bg-surface-subtle" />
            </Card>
          ))}
        </section>
      </>
    )
  }

  return (
    <section className="mb-8 grid gap-4 sm:grid-cols-2 md:grid-cols-3">
      <StatCard label="Total pesanan" value={counts.total} icon={ClipboardList} />
      <StatCard
        label="Sedang diproses"
        value={counts.inProgress}
        icon={Truck}
        tone="warning"
      />
      <StatCard label="Selesai" value={counts.completed} icon={PackageCheck} tone="success" />
    </section>
  )
}

// Kerangka mengikuti tinggi kartu pesanan akhir supaya daftar tidak melompat
// saat data tiba.
function OrderListSkeleton() {
  return (
    <div className="space-y-3" aria-hidden="true">
      {[0, 1, 2].map((index) => (
        <Card key={index} className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <span className="block h-5 w-32 rounded bg-surface-subtle" />
              <span className="mt-2 block h-5 w-48 max-w-full rounded bg-surface-subtle" />
            </div>
            <span className="h-7 w-24 rounded-full bg-surface-subtle" />
          </div>
          <span className="ml-auto mt-3 block h-5 w-24 rounded bg-surface-subtle" />
        </Card>
      ))}
    </div>
  )
}
