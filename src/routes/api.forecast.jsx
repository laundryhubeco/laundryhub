
import { createFileRoute } from '@tanstack/react-router'

export const Route = createFileRoute('/api/forecast')({
  server: {
    handlers: {
      GET: async () => {
        // API harus menggunakan alamat cloud, bukan localhost.
        const apiUrl = process.env.FORECASTING_URL

        if (!apiUrl) {
          return Response.json(
            {
              status: 'error',
              message: 'Layanan forecasting belum dikonfigurasi.',
            },
            { status: 503 },
          )
        }

        try {
          const response = await fetch(
            `${apiUrl.replace(/\/$/, '')}/forecast/next-day`,
            {
              cache: 'no-store',
            },
          )

          const result = await response.json()

          if (!response.ok) {
            return Response.json(
              {
                status: 'error',
                message: result.detail || 'Gagal mengambil prediksi.',
              },
              { status: response.status },
            )
          }

          return Response.json(result, {
            headers: {
              'Cache-Control': 'no-store',
            },
          })
        } catch (error) {
          console.error('Forecast API error:', error)

          return Response.json(
            {
              status: 'error',
              message: 'Layanan forecasting tidak dapat dihubungi.',
            },
            { status: 503 },
          )
        }
      },
    },
  },
})
