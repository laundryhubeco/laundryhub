import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { motion } from 'framer-motion'
import { ClipboardList, PackageCheck, Plus, Truck } from 'lucide-react'

import { getStaffHomeSummary } from '@/lib/api'
import { useAuth } from '@/lib/auth-context'
import { formatDateTime } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import { cardVariant, rowVariant, stagger } from '@/lib/motion'
import {
  ButtonLink,
  Card,
  EmptyState,
  ErrorState,
  LoadingState,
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
  const counts = ordersQuery.data?.counts ?? { total: 0, inProgress: 0, completed: 0 }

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

      {ordersQuery.isLoading ? (
        <LoadingState label="Memuat ringkasan dan pesanan terbaru..." cards={4} />
      ) : ordersQuery.isError ? (
        <ErrorState
          message="Ringkasan dan pesanan terbaru gagal dimuat. Coba muat ulang."
          onRetry={() => ordersQuery.refetch()}
        />
      ) : (
        <>
          <motion.section
            variants={stagger(0.07)}
            initial="hidden"
            animate="show"
            className="mb-8 grid gap-4 sm:grid-cols-2 md:grid-cols-3"
          >
            <motion.div variants={cardVariant}><StatCard label="Total pesanan" value={counts.total} icon={ClipboardList} /></motion.div>
            <motion.div variants={cardVariant}>
              <StatCard
                label="Sedang diproses"
                value={counts.inProgress}
                icon={Truck}
                tone="warning"
              />
            </motion.div>
            <motion.div variants={cardVariant}><StatCard label="Selesai" value={counts.completed} icon={PackageCheck} tone="success" /></motion.div>
          </motion.section>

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

            {orders.length === 0 ? (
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
              <motion.div
                variants={stagger(0.05)}
                initial="hidden"
                animate="show"
                className="space-y-3"
              >
                {orders.map((order) => (
                  <motion.div
                    key={order.id}
                    variants={rowVariant}
                    whileHover={{ y: -2 }}
                    transition={{ duration: 0.18 }}
                  >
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
                  </motion.div>
                ))}
              </motion.div>
            )}
          </section>
        </>
      )}
    </>
  )
}
