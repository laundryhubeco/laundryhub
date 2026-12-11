
import { useQuery } from '@tanstack/react-query'
import {
  CalendarDays,
  Database,
  RefreshCw,
  TrendingUp,
} from 'lucide-react'

import { Badge, Card, ErrorState, LoadingState } from '@/components/ui'

const numberFormatter = new Intl.NumberFormat('id-ID')

function formatNumber(value) {
  return numberFormatter.format(Number(value) || 0)
}

function formatDate(value) {
  if (!value) return '-'

  const date = new Date(`${value}T00:00:00`)

  if (Number.isNaN(date.getTime())) return value

  return new Intl.DateTimeFormat('id-ID', {
    day: 'numeric',
    month: 'long',
    year: 'numeric',
  }).format(date)
}

async function fetchForecast() {
  const response = await fetch('/api/forecast', {
    cache: 'no-store',
  })

  const result = await response.json()

  if (!response.ok || result.status !== 'success') {
    throw new Error(
      result.message || 'Gagal mengambil data prediksi pesanan.',
    )
  }

  return result
}

function ForecastValue({ label, value, description }) {
  return (
    <div className="rounded-xl border border-line bg-canvas p-4">
      <p className="text-sm font-medium text-muted">{label}</p>
      <p className="mt-2 text-3xl font-bold tracking-tight text-ink tabular-nums">
        {formatNumber(value)}
        <span className="ml-1 text-sm font-medium text-muted">pesanan</span>
      </p>
      {description ? (
        <p className="mt-1 text-xs text-muted">{description}</p>
      ) : null}
    </div>
  )
}

export function ForecastCard({ compact = false }) {
  const {
    data,
    isLoading,
    isError,
    error,
    refetch,
    isFetching,
  } = useQuery({
    queryKey: ['order-forecast'],
    queryFn: fetchForecast,
    staleTime: 5 * 60 * 1000,
    retry: 1,
  })

  if (isLoading) {
    return <LoadingState label="Memuat prediksi pesanan..." cards={1} />
  }

  if (isError) {
    return (
      <ErrorState
        message={error?.message || 'Prediksi pesanan belum dapat dimuat.'}
        onRetry={() => refetch()}
      />
    )
  }

  const prediction = data.prediction ?? {}
  const ridgePrediction = prediction.ridge ?? 0
  const weightedPrediction = prediction.weighted_ridge ?? 0

  const sourceCounts = data.orders_by_source ?? {}

  if (compact) {
    return (
      <Card className="p-4 sm:p-5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <TrendingUp className="size-5 text-brand" />
              <h2 className="font-bold text-ink">Prediksi Pesanan</h2>
            </div>
            <p className="mt-1 text-sm text-muted">
              Perkiraan pesanan untuk {formatDate(data.forecast_date)}
            </p>
          </div>

          <Badge tone="warning" size="compact">
            Simulasi
          </Badge>
        </div>

        <div className="mt-4 flex items-end justify-between gap-3">
          <div>
            <p className="text-3xl font-bold text-ink tabular-nums">
              {formatNumber(ridgePrediction)}
            </p>
            <p className="text-sm text-muted">Pesanan diperkirakan</p>
          </div>

          <button
            type="button"
            onClick={() => refetch()}
            disabled={isFetching}
            aria-label="Perbarui prediksi"
            className="grid size-10 place-items-center rounded-lg border border-control text-muted transition hover:bg-canvas hover:text-brand disabled:opacity-50"
          >
            <RefreshCw
              className={`size-4 ${isFetching ? 'animate-spin' : ''}`}
            />
          </button>
        </div>

        <p className="mt-3 text-xs text-muted">
          Menggunakan model {data.model_utama}. Data yang digunakan masih
          berupa data simulasi.
        </p>
      </Card>
    )
  }

  return (
    <Card className="p-4 sm:p-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <TrendingUp className="size-5 text-brand" />
            <h2 className="text-lg font-bold text-ink">
              Prediksi Pesanan Laundry
            </h2>
          </div>
          <p className="mt-1 text-sm text-muted">
            Perkiraan jumlah pesanan untuk hari berikutnya berdasarkan data
            historis.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Badge tone="warning">Simulasi data sintetis</Badge>
          <button
            type="button"
            onClick={() => refetch()}
            disabled={isFetching}
            aria-label="Perbarui prediksi"
            title="Perbarui prediksi"
            className="grid size-10 shrink-0 place-items-center rounded-lg border border-control text-muted transition hover:bg-canvas hover:text-brand disabled:opacity-50"
          >
            <RefreshCw
              className={`size-4 ${isFetching ? 'animate-spin' : ''}`}
            />
          </button>
        </div>
      </div>

      <div className="mt-5 grid gap-3 sm:grid-cols-2">
        <ForecastValue
          label="Prediksi utama (Ridge Baseline)"
          value={ridgePrediction}
          description="Model utama yang digunakan"
        />

        <ForecastValue
          label="Prediksi alternatif (Weighted Ridge)"
          value={weightedPrediction}
          description="Model pembanding"
        />
      </div>

      <div className="mt-5 grid gap-4 border-t border-line pt-4 sm:grid-cols-2">
        <div className="flex items-start gap-3">
          <CalendarDays className="mt-0.5 size-5 text-muted" />
          <div>
            <p className="text-xs font-medium text-muted">Tanggal prediksi</p>
            <p className="mt-1 text-sm font-semibold text-ink">
              {formatDate(data.forecast_date)}
            </p>
            <p className="mt-1 text-xs text-muted">
              Data tersedia sampai {formatDate(data.data_through_date)}
            </p>
          </div>
        </div>

        <div className="flex items-start gap-3">
          <Database className="mt-0.5 size-5 text-muted" />
          <div>
            <p className="text-xs font-medium text-muted">Data yang dianalisis</p>
            <p className="mt-1 text-sm font-semibold text-ink">
              {formatNumber(data.total_orders)} pesanan
            </p>
            <p className="mt-1 text-xs text-muted">
              {formatNumber(data.history_days)} hari data historis
            </p>
          </div>
        </div>
      </div>

      <div className="mt-5 rounded-xl border border-line p-4">
        <h3 className="text-sm font-bold text-ink">Sumber data pesanan</h3>

        <div className="mt-3 grid grid-cols-3 gap-3">
          <div>
            <p className="text-xs text-muted">Historis</p>
            <p className="mt-1 font-bold text-ink tabular-nums">
              {formatNumber(sourceCounts.historical)}
            </p>
          </div>

          <div>
            <p className="text-xs text-muted">Sintetis</p>
            <p className="mt-1 font-bold text-ink tabular-nums">
              {formatNumber(sourceCounts.synthetic)}
            </p>
          </div>

          <div>
            <p className="text-xs text-muted">Website</p>
            <p className="mt-1 font-bold text-ink tabular-nums">
              {formatNumber(sourceCounts.web)}
            </p>
          </div>
        </div>
      </div>

      <p className="mt-4 text-xs leading-relaxed text-muted">
        Catatan: Hasil prediksi ini masih berupa simulasi menggunakan data
        sintetis dan belum menggambarkan kondisi operasional UMKM sebenarnya.
      </p>
    </Card>
  )
}
