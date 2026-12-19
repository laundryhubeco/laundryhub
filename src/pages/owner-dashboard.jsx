import { Suspense, lazy, useEffect, useRef, useState } from 'react'

import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { motion } from 'framer-motion'
import {
  Activity,
  ClipboardList,
  Coins,
  CreditCard,
  PackageCheck,
  ReceiptText,
} from 'lucide-react'

import { getOwnerDashboard } from '@/lib/api'
import { formatDate } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import { ORDER_STATUS_LABELS } from '@/lib/constants'
import { easeOutExpo } from '@/lib/motion'
import { AnimatedNumber } from '@/components/animated-number'
import {
  ButtonLink,
  Card,
  ErrorState,
  PageHeader,
  PaymentBadge,
  StatusBadge,
} from '@/components/ui'
import { ChartEmpty, ChartSkeleton, SectionHeading } from '@/components/dashboard-parts'

import { ForecastCard } from '@/components/forecast-card'

// recharts cukup besar dan grafik berada di bawah lipatan. Modulnya baru diunduh
// saat bagian grafik mendekati viewport, jadi tidak ikut menahan layar pertama.
const TrendChart = lazy(() =>
  import('@/components/trend-chart').then((mod) => ({ default: mod.TrendChart })),
)

const STATUS_TONE_CLASSES = {
  received: 'bg-brand',
  washing: 'bg-status-washing',
  drying: 'bg-warning',
  ironing: 'bg-status-ironing',
  completed: 'bg-success',
}

export function OwnerDashboard() {
  const dashboardQuery = useQuery({
    queryKey: ['dashboard', 'owner'],
    queryFn: () => getOwnerDashboard(),
  })

  // Header memakai teks final di semua state supaya tidak ada reflow saat data tiba,
  // dan supaya kalimat terbesar di layar pertama sudah ada di HTML SSR.
  const header = (
    <PageHeader
      title="Overview"
      subtitle="Ringkasan operasional, pendapatan, dan performa layanan laundry."
      action={
        <ButtonLink to="/app/orders" variant="secondary" icon={ClipboardList}>
          Lihat semua pesanan
        </ButtonLink>
      }
    />
  )

  if (dashboardQuery.isError) {
    return (
      <>
        {header}
        <ErrorState
          message="Data dashboard belum dapat dimuat. Periksa koneksi lalu coba lagi."
          onRetry={() => dashboardQuery.refetch()}
        />
      </>
    )
  }

  // Kerangka metrik dan kartu prediksi tampil lebih dulu, jadi permintaan prediksi
  // berjalan bersamaan dengan data dashboard, bukan sesudahnya.
  if (!dashboardQuery.data) {
    return (
      <>
        {header}
        <MetricsSection summary={undefined} />
        <div className="mb-6">
          <ForecastCard />
        </div>
      </>
    )
  }

  const { summary, dailyRevenue, dailyOrders, topServices, ordersByStatus, recentOrders } = dashboardQuery.data
  const chartPeriod = dailyOrders.length
    ? `${formatDate(dailyOrders[0].date)} – ${formatDate(dailyOrders[dailyOrders.length - 1].date)}`
    : 'Periode 7 hari terakhir'

  return (
    <>
      {header}

      <MetricsSection summary={summary} />

      <div className="mb-6">
        <ForecastCard history={dailyOrders} />
      </div>

      <TrendChartsSection
        chartPeriod={chartPeriod}
        dailyOrders={dailyOrders}
        dailyRevenue={dailyRevenue}
      />

      <section
        aria-label="Distribusi status operasional"
        className="mb-8"
      >
        <Card className="p-5 sm:p-6">
          <SectionHeading title="Distribusi status" detail={`${summary.totalOrders} pesanan`} />
          <div className="grid gap-3 sm:grid-cols-2">
            {ordersByStatus.map(({ status, count }) => (
              <div
                key={status}
                className="flex items-center justify-between gap-3 rounded-lg border border-line bg-canvas px-4 py-3"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span aria-hidden="true" className={`size-2.5 shrink-0 rounded-full ${STATUS_TONE_CLASSES[status] ?? 'bg-muted'}`} />
                  <span className="truncate text-sm font-semibold text-ink">{ORDER_STATUS_LABELS[status]}</span>
                </div>
                <span className="text-base font-bold tabular-nums text-ink">{count}</span>
              </div>
            ))}
          </div>
        </Card>
      </section>

      <section
        aria-label="Layanan terlaris dan pesanan terbaru"
        className="mb-8 grid items-stretch gap-6 xl:grid-cols-12"
      >
        <div className="xl:col-span-5">
        <Card className="h-full p-5 sm:p-6">
          <SectionHeading title="Layanan terlaris" detail="Pendapatan layanan" />
          {topServices.length === 0 ? (
            <ChartEmpty message="Belum ada layanan yang tercatat dalam pesanan." />
          ) : (
            <ul className="space-y-4" aria-label="Daftar layanan terlaris">
              {topServices.map((service) => {
                const maxRevenue = topServices[0].revenue || 1
                const width = `${Math.max(8, Math.round((service.revenue / maxRevenue) * 100))}%`
                return (
                  <li key={service.serviceName}>
                    <div className="flex items-start justify-between gap-3">
                      <span className="min-w-0 truncate text-sm font-semibold text-ink">{service.serviceName}</span>
                      <span className="shrink-0 text-xs tabular-nums text-muted">{service.quantity} unit</span>
                    </div>
                    <div className="mt-2 h-2 overflow-hidden rounded-full bg-surface-subtle">
                      <motion.div
                        initial={{ width: 0 }}
                        whileInView={{ width }}
                        viewport={{ once: true }}
                        transition={{ duration: 0.7, ease: easeOutExpo }}
                        className="h-full rounded-full bg-brand"
                      />
                    </div>
                    <p className="mt-1 text-xs tabular-nums text-muted">{formatRupiah(service.revenue)}</p>
                  </li>
                )
              })}
            </ul>
          )}
        </Card>
        </div>

        <div className="xl:col-span-7">
        <Card className="h-full overflow-hidden">
          <div className="flex items-center justify-between gap-3 border-b border-line px-5 py-4 sm:px-6">
            <div>
              <h2 className="text-lg font-bold text-ink">Pesanan terbaru</h2>
              <p className="mt-0.5 text-sm text-muted">Pesanan terbaru yang tercatat</p>
            </div>
            <Link to="/app/orders" className="inline-flex min-h-11 items-center rounded-lg px-2 text-sm font-semibold text-brand hover:bg-brand-container hover:text-brand-on-container active:bg-brand-container">
              Lihat semua
            </Link>
          </div>

          {recentOrders.length === 0 ? (
            <ChartEmpty message="Belum ada pesanan yang tercatat." />
          ) : (
            <>
              <div className="hidden overflow-x-auto md:block">
                <table className="w-full text-left">
                  <thead className="bg-surface-subtle">
                    <tr>
                      <th scope="col" className="px-5 py-3 text-xs font-semibold text-muted sm:px-6">No. pesanan</th>
                      <th scope="col" className="px-5 py-3 text-xs font-semibold text-muted">Status</th>
                      <th scope="col" className="px-5 py-3 text-xs font-semibold text-muted">Pembayaran</th>
                      <th scope="col" className="px-5 py-3 text-right text-xs font-semibold text-muted sm:px-6">Total</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {recentOrders.map((order) => <RecentOrderRow key={order.id} order={order} />)}
                  </tbody>
                </table>
              </div>
              <div className="divide-y divide-line md:hidden">
                {recentOrders.map((order) => (
                  <div key={order.id}>
                    <Link to="/app/orders/$orderId" params={{ orderId: order.id }} className="block px-5 py-4 transition-colors hover:bg-canvas focus-visible:relative focus-visible:z-10">
                      <div className="flex items-center justify-between gap-3">
                        <span className="font-mono text-xs font-semibold text-ink">{order.orderCode}</span>
                        <StatusBadge status={order.status} size="compact" />
                      </div>
                      <div className="mt-3 flex items-center justify-between gap-3">
                        <span className="text-xs text-muted">{formatDate(order.receivedAt)}</span>
                        <PaymentBadge status={order.paymentStatus} size="compact" />
                      </div>
                      <p className="mt-2 text-right text-sm font-semibold tabular-nums text-ink">{formatRupiah(order.totalAmount)}</p>
                    </Link>
                  </div>
                ))}
              </div>
            </>
          )}
        </Card>
        </div>
      </section>

      <p className="flex items-center gap-2 text-sm text-muted">
        <PackageCheck aria-hidden="true" className="size-4" />
        Angka dihitung langsung dari pesanan dan pembayaran yang tersimpan.
      </p>
    </>
  )
}

function MetricsSection({ summary }) {
  if (!summary) {
    return (
      <>
        <p role="status" className="sr-only">
          Memuat ringkasan operasional...
        </p>
        <section
          aria-busy="true"
          aria-label="Empat metrik utama operasional"
          className="mb-8 grid items-stretch gap-4 sm:grid-cols-2 xl:grid-cols-4"
        >
          <MetricCardSkeleton />
          <MetricCardSkeleton />
          <MetricCardSkeleton />
          <MetricCardSkeleton />
        </section>
      </>
    )
  }

  return (
    <section
      aria-label="Empat metrik utama operasional"
      className="mb-8 grid items-stretch gap-4 sm:grid-cols-2 xl:grid-cols-4"
    >
      <MetricCard label="Total pesanan" value={summary.totalOrders} icon={ReceiptText} hint="Sepanjang waktu" />
      <MetricCard label="Pendapatan total" value={summary.revenue} icon={Coins} compact format="rupiah" hint="Sepanjang waktu" />
      <MetricCard label="Pesanan aktif" value={summary.inProgressOrders} icon={Activity} hint="Dalam proses" />
      <MetricCard
        label="Belum lunas"
        value={summary.unpaidOrders}
        icon={CreditCard}
        tone="danger"
        hint={`${formatRupiah(summary.receivable)} sisa tagihan`}
      />
    </section>
  )
}

// Tinggi kerangka mengikuti kartu akhir (baris label, ikon, nilai, hint) supaya
// penggantian kerangka ke isi tidak menggeser kartu prediksi di bawahnya.
function MetricCardSkeleton() {
  return (
    <Card className="flex h-full flex-col justify-between gap-3 p-5 sm:p-6">
      <span className="flex items-center justify-between gap-3">
        <span className="h-5 w-24 rounded bg-surface-subtle" />
        <span className="size-9 shrink-0 rounded-lg bg-surface-subtle" />
      </span>
      <span className="flex flex-wrap items-end justify-between gap-x-3 gap-y-1">
        <span className="h-8 w-28 rounded bg-surface-subtle" />
        <span className="h-5 w-20 rounded bg-surface-subtle" />
      </span>
    </Card>
  )
}

function MetricCard({ label, value, icon: Icon, hint, tone = 'brand', compact = false, format = 'number' }) {
  const iconTone = tone === 'danger'
    ? 'border-danger/20 bg-danger-container text-danger-on-container'
    : 'border-brand/15 bg-brand-container text-brand-on-container'
  return (
    <Card className="flex h-full flex-col justify-between gap-3 p-5 sm:p-6">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold text-muted">{label}</h2>
        <span className={`grid size-9 shrink-0 place-items-center rounded-lg border ${iconTone}`}>
          <Icon aria-hidden="true" className="size-4" />
        </span>
      </div>
      <div className="flex flex-wrap items-end justify-between gap-x-3 gap-y-1">
        <p className={`${compact ? 'text-xl sm:text-2xl' : 'text-2xl sm:text-3xl'} font-bold tracking-tight tabular-nums text-ink`}>
          <AnimatedNumber value={value} format={format} />
        </p>
        {hint ? <span className="text-xs leading-5 text-muted">{hint}</span> : null}
      </div>
    </Card>
  )
}

// Grafik dimuat saat bagiannya mendekati viewport. Skeleton memakai tinggi yang
// sama dengan kartu akhir supaya tidak ada pergeseran saat grafik muncul.
function TrendChartsSection({ chartPeriod, dailyOrders, dailyRevenue }) {
  const sectionRef = useRef(null)
  const [shouldLoad, setShouldLoad] = useState(false)

  useEffect(() => {
    const node = sectionRef.current
    if (!node || shouldLoad) return undefined

    if (typeof IntersectionObserver === 'undefined') {
      const frame = requestAnimationFrame(() => setShouldLoad(true))
      return () => cancelAnimationFrame(frame)
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) setShouldLoad(true)
      },
      { rootMargin: '300px 0px' },
    )

    observer.observe(node)
    return () => observer.disconnect()
  }, [shouldLoad])

  return (
    <section
      ref={sectionRef}
      aria-label="Tren operasional 7 hari terakhir"
      className="mb-8 grid items-stretch gap-6 lg:grid-cols-2"
    >
      {shouldLoad ? (
        <Suspense
          fallback={
            <>
              <ChartSkeleton />
              <ChartSkeleton />
            </>
          }
        >
          <TrendChart
            title="Pesanan diterima"
            detail={`${chartPeriod} · pesanan diterima per hari`}
            data={dailyOrders}
            dataKey="count"
            color="var(--color-status-washing)"
            formatter={(value) => `${value} pesanan`}
            emptyMessage="Belum ada pesanan diterima pada 7 hari terakhir."
          />
          <TrendChart
            title="Pendapatan"
            detail={`${chartPeriod} · pembayaran per hari`}
            data={dailyRevenue}
            dataKey="amount"
            color="var(--color-brand)"
            formatter={formatRupiah}
            emptyMessage="Belum ada pembayaran pada 7 hari terakhir."
            chartType="line"
          />
        </Suspense>
      ) : (
        <>
          <ChartSkeleton />
          <ChartSkeleton />
        </>
      )}
    </section>
  )
}

function RecentOrderRow({ order }) {
  return (
    <tr className="transition-colors hover:bg-canvas">
      <td className="px-5 py-4 sm:px-6">
        <Link to="/app/orders/$orderId" params={{ orderId: order.id }} className="font-mono text-xs font-semibold text-brand hover:underline">
          {order.orderCode}
        </Link>
        <p className="mt-1 text-xs text-muted">{formatDate(order.receivedAt)}</p>
      </td>
      <td className="px-5 py-4"><StatusBadge status={order.status} size="compact" /></td>
      <td className="px-5 py-4"><PaymentBadge status={order.paymentStatus} size="compact" /></td>
      <td className="px-5 py-4 text-right font-semibold tabular-nums text-ink sm:px-6">{formatRupiah(order.totalAmount)}</td>
    </tr>
  )
}
