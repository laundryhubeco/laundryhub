
import { createFileRoute } from '@tanstack/react-router'

export const Route = createFileRoute('/api/predict-duration')({
  server: {
    handlers: {
      POST: async ({ request }) => {
        const isDevelopment = process.env.NODE_ENV === 'development'

        const endpoint = isDevelopment
          ? `${(process.env.MODEL3_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')}/predict-duration`
          : process.env.MODEL3_API_URL ||
            `${new URL(request.url).origin}/api/model3`

        try {
          const body = await request.json()

          const required = [
            'received_at',
            'quantity',
            'unit_price',
            'total_amount',
            'service_name',
          ]

          const missing = required.filter(
            (field) => body[field] === undefined || body[field] === null,
          )

          if (missing.length) {
            return Response.json(
              { status: 'error', message: `Field belum lengkap: ${missing.join(', ')}` },
              { status: 400 },
            )
          }

          const response = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
            cache: 'no-store',
            signal: AbortSignal.timeout(25000),
          })

          const result = await response.json()

          if (!response.ok) {
            return Response.json(
              {
                status: 'error',
                message: result.detail || result.message || 'Prediksi gagal.',
              },
              { status: response.status },
            )
          }

          return Response.json(result, {
            status: 200,
            headers: { 'Cache-Control': 'no-store' },
          })
        } catch (error) {
          console.error('Model 3 proxy error:', error)

          return Response.json(
            { status: 'error', message: 'Layanan prediksi durasi tidak tersedia.' },
            { status: 503 },
          )
        }
      },
    },
  },
})
