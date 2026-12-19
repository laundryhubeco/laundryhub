import { useState } from 'react'

import { useQuery } from '@tanstack/react-query'
import { Phone, Plus, Users } from 'lucide-react'

import { listCustomers } from '@/lib/api'
import { formatDate } from '@/lib/format'
import {
  ButtonLink,
  Card,
  EmptyState,
  ErrorState,
  LoadingState,
  PageHeader,
  SearchBar,
} from '@/components/ui'

export function CustomersList() {
  const [search, setSearch] = useState('')
  const customersQuery = useQuery({ queryKey: ['customers'], queryFn: () => listCustomers() })

  const term = search.trim().toLowerCase()
  const customers = (customersQuery.data ?? []).filter((customer) =>
    [customer.full_name, customer.phone].some((value) =>
      String(value ?? '').toLowerCase().includes(term),
    ),
  )

  return (
    <>
      <PageHeader
        title="Pelanggan"
        subtitle="Daftar pelanggan yang bisa dipilih saat membuat pesanan."
        action={
          <ButtonLink to="/app/customers/new" icon={Plus}>
            Buat akun
          </ButtonLink>
        }
      />

      <Card className="mb-6 p-4">
        <SearchBar
          value={search}
          onChange={setSearch}
          placeholder="Cari nama atau telepon…"
        />
      </Card>

      {customersQuery.isLoading ? (
        <LoadingState />
      ) : customersQuery.isError ? (
        <ErrorState message="Gagal memuat pelanggan." onRetry={() => customersQuery.refetch()} />
      ) : customers.length === 0 ? (
        <EmptyState
          icon={Users}
          title={term ? 'Pelanggan tidak ditemukan' : 'Belum ada pelanggan'}
          description={
            term
              ? 'Coba kata kunci lain.'
              : 'Buatkan akun untuk pelanggan yang datang langsung ke laundry.'
          }
          action={
            !term ? (
              <ButtonLink to="/app/customers/new" icon={Plus}>
                Buat akun
              </ButtonLink>
            ) : null
          }
        />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {customers.map((customer) => (
            <div key={customer.id} className="h-full">
              <Card className="h-full p-4">
                <div className="flex items-start gap-3">
                  <span className="grid size-10 shrink-0 place-items-center rounded-lg border border-brand/15 bg-brand-container font-bold text-brand-on-container">
                    {customer.full_name.charAt(0).toUpperCase()}
                  </span>
                  <div className="min-w-0">
                    <p className="truncate font-bold text-ink">{customer.full_name}</p>
                    <p className="flex items-center gap-1 text-sm text-muted">
                      <Phone aria-hidden="true" className="size-4" />
                      {customer.phone || 'Tanpa telepon'}
                    </p>
                    <p className="mt-1 text-xs text-muted">Bergabung {formatDate(customer.created_at)}</p>
                  </div>
                </div>
              </Card>
            </div>
          ))}
        </div>
      )}
    </>
  )
}
