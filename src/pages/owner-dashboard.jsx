import { useQuery } from '@tanstack/react-query'
import { Link } from '@tanstack/react-router'
import { motion } from 'framer-motion'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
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
import { cardVariant, easeOutExpo, fadeUp, rowVariant, stagger } from '@/lib/motion'
import { AnimatedNumber } from '@/components/animated-number'
import {
  ButtonLink,
  Card,
  ErrorState,
  LoadingState,
  PageHeader,
  PaymentBadge,
  StatusBadge,
} from '@/components/ui'

import { ForecastCard } from '@/components/forecast-card'

const STATUS_TONE_CLASSES = {
  received: 'bg-brand',
  washing: 'bg-status-washing',
  drying: 'bg-warning',
  ironing: 'bg-status-ironing',
  completed: 'bg-success',
}

const shortDateFormatter = new Intl.DateTimeFormat('id-ID', {
  timeZone: 'Asia/Jakarta',
  day: '2-digit',
  month: 'short',
})

// Nilai dari server berupa tanggal kalender (YYYY-MM-DD) dalam zona Jakarta.
// Tanpa offset eksplisit, `new Date('...T00:00:00')` bisa bergeser satu hari
// pada perangkat yang zona waktunya berbeda.
const shortDate = (value) => {
  if (!value) return '-'
  const date = new Date(`${value}T00:00:00+07:00`)
  return Number.isNaN(date.getTime()) ? '-' : shortDateFormatter.format(date)
}

export function OwnerDashboard() {
  const dashboardQuery = useQuery({
    queryKey: ['dashboard', 'owner'],
    queryFn: () => getOwnerDashboard(),
  })

  if (dashboardQuery.isLoading) {
    return (
      <>
        <PageHeader title="Overview" subtitle="Ringkasan operasional laundry." />
        <LoadingState label="Memuat ringkasan operasional..." cards={4} />
      </>
    )
  }

  if (dashboardQuery.isError) {
    return (
      <>
        <PageHeader title="Overview" subtitle="Ringkasan operasional laundry." />
        <ErrorState
          message="Data dashboard belum dapat dimuat. Periksa koneksi lalu coba lagi."
          onRetry={() => dashboardQuery.refetch()}
        />
      </>
    )
  }

  const { summary, dailyRevenue, dailyOrders, topServices, ordersByStatus, recentOrders } = dashboardQuery.data
  const chartPeriod = dailyOrders.length
    ? `${formatDate(dailyOrders[0].date)} – ${formatDate(dailyOrders[dailyOrders.length - 1].date)}`
    : 'Periode 7 hari terakhir'

  return (
    <>
      <PageHeader
        title="Overview"
        subtitle="Ringkasan operasional, pendapatan, dan performa layanan laundry."
        action={
          <ButtonLink to="/app/orders" variant="secondary" icon={ClipboardList}>
            Lihat semua pesanan
          </ButtonLink>
        }
      />

      <div className="mb-6">
        <ForecastCard />
      </div>

      <motion.section
        aria-label="Empat metrik utama operasional"
        variants={stagger(0.07)}
        initial="hidden"
        animate="show"
        className="mb-8 grid items-stretch gap-4 sm:grid-cols-2 xl:grid-cols-4"
      >
        <motion.div variants={cardVariant} whileHover={{ y: -3 }} className="h-full">
          <MetricCard label="Total pesanan" value={summary.totalOrders} icon={ReceiptText} hint="Sepanjang waktu" />
        </motion.div>
        <motion.div variants={cardVariant} whileHover={{ y: -3 }} className="h-full">
          <MetricCard label="Pendapatan total" value={summary.revenue} icon={Coins} compact format="rupiah" hint="Sepanjang waktu" />
        </motion.div>
        <motion.div variants={cardVariant} whileHover={{ y: -3 }} className="h-full">
          <MetricCard label="Pesanan aktif" value={summary.inProgressOrders} icon={Activity} hint="Dalam proses" />
        </motion.div>
        <motion.div variants={cardVariant} whileHover={{ y: -3 }} className="h-full">
          <MetricCard
            label="Belum lunas"
            value={summary.unpaidOrders}
            icon={CreditCard}
            tone="danger"
            hint={`${formatRupiah(summary.receivable)} sisa tagihan`}
          />
        </motion.div>
      </motion.section>

      <motion.section
        aria-label="Tren operasional 7 hari terakhir"
        variants={stagger(0.08)}
        initial="hidden"
        animate="show"
        className="mb-8 grid items-stretch gap-6 lg:grid-cols-2"
      >
        <motion.div variants={fadeUp}>
          <TrendChart
            title="Pesanan diterima"
            detail={`${chartPeriod} · pesanan diterima per hari`}
            data={dailyOrders}
            dataKey="count"
            color="var(--color-status-washing)"
            formatter={(value) => `${value} pesanan`}
            emptyMessage="Belum ada pesanan diterima pada 7 hari terakhir."
          />
        </motion.div>
        <motion.div variants={fadeUp}>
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
        </motion.div>
      </motion.section>

      <motion.section
        aria-label="Distribusi status operasional"
        variants={fadeUp}
        initial="hidden"
        animate="show"
        className="mb-8"
      >
        <Card className="p-5 sm:p-6">
          <SectionHeading title="Distribusi status" detail={`${summary.totalOrders} pesanan`} />
          <div className="grid gap-3 sm:grid-cols-2">
            {ordersByStatus.map(({ status, count }, index) => (
              <motion.div
                key={status}
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.05 + index * 0.04, duration: 0.26, ease: easeOutExpo }}
                className="flex items-center justify-between gap-3 rounded-lg border border-line bg-canvas px-4 py-3"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span aria-hidden="true" className={`size-2.5 shrink-0 rounded-full ${STATUS_TONE_CLASSES[status] ?? 'bg-muted'}`} />
                  <span className="truncate text-sm font-semibold text-ink">{ORDER_STATUS_LABELS[status]}</span>
                </div>
                <span className="text-base font-bold tabular-nums text-ink">{count}</span>
              </motion.div>
            ))}
          </div>
        </Card>
      </motion.section>

      <motion.section
        aria-label="Layanan terlaris dan pesanan terbaru"
        variants={stagger(0.08)}
        initial="hidden"
        animate="show"
        className="mb-8 grid items-stretch gap-6 xl:grid-cols-12"
      >
        <motion.div variants={fadeUp} className="xl:col-span-5">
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
        </motion.div>

        <motion.div variants={fadeUp} className="xl:col-span-7">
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
                      <th scope="col" className="px-5 py-3 text-xs font-bold uppercase tracking-wide text-muted sm:px-6">No. pesanan</th>
                      <th scope="col" className="px-5 py-3 text-xs font-bold uppercase tracking-wide text-muted">Status</th>
                      <th scope="col" className="px-5 py-3 text-xs font-bold uppercase tracking-wide text-muted">Pembayaran</th>
                      <th scope="col" className="px-5 py-3 text-right text-xs font-bold uppercase tracking-wide text-muted sm:px-6">Total</th>
                    </tr>
                  </thead>
                  <motion.tbody
                    variants={stagger(0.04)}
                    initial="hidden"
                    animate="show"
                    className="divide-y divide-line"
                  >
                    {recentOrders.map((order) => <RecentOrderRow key={order.id} order={order} />)}
                  </motion.tbody>
                </table>
              </div>
              <motion.div
                variants={stagger(0.04)}
                initial="hidden"
                animate="show"
                className="divide-y divide-line md:hidden"
              >
                {recentOrders.map((order) => (
                  <motion.div key={order.id} variants={rowVariant}>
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
                  </motion.div>
                ))}
              </motion.div>
            </>
          )}
        </Card>
        </motion.div>
      </motion.section>

      <p className="flex items-center gap-2 text-sm text-muted">
        <PackageCheck aria-hidden="true" className="size-4" />
        Angka dihitung langsung dari pesanan dan pembayaran yang tersimpan.
      </p>
    </>
  )
}

function MetricCard({ label, value, icon: Icon, hint, tone = 'brand', compact = false, format = 'number' }) {
  const iconTone = tone === 'danger'
    ? 'bg-danger-container text-danger-on-container'
    : 'bg-brand-container text-brand-on-container'
  return (
    <Card className="flex h-full flex-col justify-between gap-3 p-5 sm:p-6">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold text-muted">{label}</h2>
        <span className={`grid size-9 shrink-0 place-items-center rounded-lg ${iconTone}`}>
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

function SectionHeading({ title, detail }) {
  return (
    <header className="mb-5 flex items-start justify-between gap-3 border-b border-line pb-3">
      <h2 className="text-base font-bold text-ink sm:text-lg">{title}</h2>
      <span className="shrink-0 text-xs text-muted sm:text-sm">{detail}</span>
    </header>
  )
}

function TrendChart({ title, detail, data, dataKey, color, formatter, emptyMessage, chartType = 'bar' }) {
  const hasValues = data.some((item) => Number(item[dataKey]) > 0)
  const Chart = chartType === 'line' ? LineChart : BarChart

  return (
    <Card className="p-5 sm:p-6">
      <SectionHeading title={title} detail={detail} />
      {!hasValues ? (
        <ChartEmpty message={emptyMessage} />
      ) : (
        <>
          <div className="h-64" role="img" aria-label={`${title}, ${detail}`}>
            <ResponsiveContainer width="100%" height="100%">
              <Chart data={data} margin={{ top: 12, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="var(--color-line)" vertical={false} />
                <XAxis
                  dataKey="date"
                  tickFormatter={shortDate}
                  tick={{ fill: 'var(--color-muted)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  minTickGap={20}
                />
                <YAxis
                  tickFormatter={(value) => dataKey === 'amount'
                    ? `${Math.round(Number(value) / 1000)}rb`
                    : String(value)}
                  tick={{ fill: 'var(--color-muted)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  width={56}
                  allowDecimals={false}
                />
                <Tooltip
                  formatter={(value) => [formatter(value), title]}
                  labelFormatter={(value) => `Tanggal ${shortDate(value)}`}
                  contentStyle={{
                    border: '1px solid var(--color-line)',
                    borderRadius: '8px',
                    boxShadow: 'var(--shadow-overlay)',
                  }}
                />
                {chartType === 'line' ? (
                  <Line
                    dataKey={dataKey}
                    type="monotone"
                    stroke={color}
                    strokeWidth={2.5}
                    dot={{ r: 3, fill: color, strokeWidth: 0 }}
                    activeDot={{ r: 5, stroke: 'var(--color-surface)', strokeWidth: 2 }}
                    animationDuration={700}
                    animationEasing="ease-out"
                  />
                ) : (
                  <Bar
                    dataKey={dataKey}
                    fill={color}
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                    animationDuration={700}
                    animationEasing="ease-out"
                  />
                )}
              </Chart>
            </ResponsiveContainer>
          </div>
          <ul className="sr-only" aria-label={`Rincian ${title.toLowerCase()} per hari`}>
            {data.map((item) => (
              <li key={item.date}>{shortDate(item.date)}: {formatter(item[dataKey])}</li>
            ))}
          </ul>
        </>
      )}
    </Card>
  )
}

function ChartEmpty({ message }) {
  return <p className="flex min-h-40 items-center justify-center text-center text-sm text-muted">{message}</p>
}

function RecentOrderRow({ order }) {
  return (
    <motion.tr variants={rowVariant} className="transition-colors hover:bg-canvas">
      <td className="px-5 py-4 sm:px-6">
        <Link to="/app/orders/$orderId" params={{ orderId: order.id }} className="font-mono text-xs font-semibold text-brand hover:underline">
          {order.orderCode}
        </Link>
        <p className="mt-1 text-xs text-muted">{formatDate(order.receivedAt)}</p>
      </td>
      <td className="px-5 py-4"><StatusBadge status={order.status} size="compact" /></td>
      <td className="px-5 py-4"><PaymentBadge status={order.paymentStatus} size="compact" /></td>
      <td className="px-5 py-4 text-right font-semibold tabular-nums text-ink sm:px-6">{formatRupiah(order.totalAmount)}</td>
    </motion.tr>
  )
}
