import { createFileRoute } from '@tanstack/react-router'

// Prediksi dihitung Python dalam hitungan detik dan isinya per hari, jadi hasil
// terakhir disimpan sebentar di memori proses. Permintaan yang datang bersamaan
// berbagi satu komputasi, bukan memicu satu per satu.
const CACHE_TTL_MS = 10 * 60 * 1000
const CACHE_HEADERS = { 'Cache-Control': 'private, max-age=60' }

let cache = null
let inflight = null

async function fetchForecast(apiUrl) {
  const response = await fetch(`${apiUrl.replace(/\/$/, '')}/forecast/next-day`, {
    cache: 'no-store',
  })

  const result = await response.json().catch(() => null)

  if (!response.ok || !result) {
    const error = new Error(result?.detail || 'Gagal mengambil prediksi.')
    error.status = response.status
    throw error
  }

  return result
}

export const Route = createFileRoute('/api/forecast')({
  server: {
    handlers: {
      GET: async () => {
        // API harus menggunakan alamat cloud, bukan localhost.
        const apiUrl =
          process.env.FORECASTING_URL ||
          process.env.FORECAST_API_URL ||
          (process.env.NODE_ENV === 'development'
            ? 'http://127.0.0.1:8000'
            : null)

        if (!apiUrl) {
          return Response.json(
            {
              status: 'error',
              message: 'Layanan forecasting belum dikonfigurasi.',
            },
            { status: 503 },
          )
        }

        if (cache && cache.expiresAt > Date.now()) {
          return Response.json(cache.body, {
            headers: { ...CACHE_HEADERS, 'X-Forecast-Cache': 'hit' },
          })
        }

        inflight ??= fetchForecast(apiUrl)
          .then((body) => {
            cache = { body, expiresAt: Date.now() + CACHE_TTL_MS }
            return body
          })
          .finally(() => {
            inflight = null
          })

        try {
          const body = await inflight

          return Response.json(body, {
            headers: { ...CACHE_HEADERS, 'X-Forecast-Cache': 'miss' },
          })
        } catch (error) {
          if (!error.status) {
            console.error('Forecast API error:', error)

            return Response.json(
              {
                status: 'error',
                message: 'Layanan forecasting tidak dapat dihubungi.',
              },
              { status: 503 },
            )
          }

          return Response.json(
            { status: 'error', message: error.message },
            { status: error.status },
          )
        }
      },
    },
  },
})
