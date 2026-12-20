import { useMemo, useState } from 'react'

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { motion } from 'framer-motion'
import { Info, Pencil, Plus, Save, SearchX, Shirt, Trash2, X } from 'lucide-react'

import { createService, deleteService, listAllServices, updateService } from '@/lib/api'
import { SERVICE_UNITS } from '@/lib/constants'
import { errorMessage } from '@/lib/error-message'
import { stateChange } from '@/lib/motion'
import {
  filterServices,
  serviceStatusCounts,
  SERVICE_LIMITS,
  validateServiceForm,
} from '@/lib/service-catalog'
import { useToast } from '@/lib/toast-context'
import {
  Button,
  Card,
  EmptyState,
  ErrorState,
  Field,
  Input,
  LoadingState,
  Modal,
  PageHeader,
  SearchBar,
  Select,
  Textarea,
} from '@/components/ui'
import { ServicePrice, ServiceStatusBadge, ServiceUnitTile } from '@/components/service-ui'

const EMPTY_FORM = { name: '', description: '', unit: 'kg', price: '', isActive: true }
const EMPTY_SERVICES = []

const STATUS_FILTERS = [
  { value: 'all', label: 'Semua' },
  { value: 'active', label: 'Aktif' },
  { value: 'inactive', label: 'Nonaktif' },
]

const FIELD_IDS = {
  name: 'service-name',
  description: 'service-description',
  unit: 'service-unit',
  price: 'service-price',
}

export function ServicesPage() {
  const queryClient = useQueryClient()
  const toast = useToast()
  const [editing, setEditing] = useState(null)
  const [deleting, setDeleting] = useState(null)
  const [form, setForm] = useState(EMPTY_FORM)
  const [errors, setErrors] = useState({})
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')

  const servicesQuery = useQuery({ queryKey: ['services', 'all'], queryFn: () => listAllServices() })

  const mutation = useMutation({
    mutationFn: (payload) =>
      payload.id
        ? updateService({ data: payload })
        : createService({ data: payload }),
    onSuccess: (_service, payload) => {
      queryClient.invalidateQueries({ queryKey: ['services'] })
      setEditing(null)
      setErrors({})
      setForm(EMPTY_FORM)
      toast.success(
        payload.id
          ? `Layanan "${payload.name}" diperbarui.`
          : `Layanan "${payload.name}" ditambahkan.`,
      )
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const deleteMutation = useMutation({
    mutationFn: (service) => deleteService({ data: { id: service.id } }),
    onSuccess: (_removed, service) => {
      queryClient.invalidateQueries({ queryKey: ['services'] })
      setDeleting(null)
      toast.success(`Layanan "${service.name}" dihapus.`)
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const openCreate = () => {
    setEditing({ isNew: true })
    setForm(EMPTY_FORM)
    setErrors({})
  }

  const openEdit = (service) => {
    setEditing(service)
    setErrors({})
    setForm({
      name: service.name,
      description: service.description ?? '',
      unit: service.unit,
      price: String(service.price),
      isActive: service.isActive,
    })
  }

  const closeModal = () => {
    if (mutation.isPending) return
    setEditing(null)
    setErrors({})
  }

  const closeDelete = () => {
    if (deleteMutation.isPending) return
    setDeleting(null)
  }

  const submit = (event) => {
    event.preventDefault()
    if (mutation.isPending) return

    const result = validateServiceForm(form)
    if (!result.valid) {
      setErrors(result.errors)
      const firstInvalidField = Object.keys(FIELD_IDS).find((field) => result.errors[field])
      if (firstInvalidField) document.getElementById(FIELD_IDS[firstInvalidField])?.focus()
      return
    }

    setErrors({})
    const payload = { ...result.data }
    if (editing?.id) payload.id = editing.id
    mutation.mutate(payload)
  }

  const services = servicesQuery.data ?? EMPTY_SERVICES
  const counts = useMemo(() => serviceStatusCounts(services), [services])
  const filteredServices = useMemo(
    () => filterServices(services, { query: search, status: statusFilter }),
    [services, search, statusFilter],
  )
  const hasActiveFilters = search.trim() !== '' || statusFilter !== 'all'
  const resetFilters = () => {
    setSearch('')
    setStatusFilter('all')
  }

  const previewUnit = SERVICE_UNITS.includes(form.unit) ? form.unit : 'kg'
  const previewPrice = (() => {
    const raw = form.price.trim()
    if (!/^\d+(?:\.\d{1,2})?$/.test(raw)) return null
    const value = Number(raw)
    return Number.isFinite(value) && value > 0 && value <= SERVICE_LIMITS.priceMax ? value : null
  })()

  return (
    <>
      <PageHeader
        title="Kelola layanan"
        subtitle="Atur daftar layanan, satuan, tarif, dan status untuk transaksi baru."
        action={
          servicesQuery.isSuccess && services.length > 0 ? (
            <Button icon={Plus} onClick={openCreate}>Tambah layanan</Button>
          ) : null
        }
      />

      <aside
        className="mb-4 flex items-start gap-3 rounded-xl border border-line bg-surface p-4 text-sm leading-5 text-muted"
      >
        <span
          aria-hidden="true"
          className="grid size-9 shrink-0 place-items-center rounded-lg border border-brand/15 bg-brand-container text-brand-on-container"
        >
          <Info className="size-4" />
        </span>
        <p>Tarif dan status baru berlaku untuk pesanan berikutnya. Pesanan lama tetap memakai harga saat dibuat.</p>
      </aside>

      {servicesQuery.isLoading ? (
        <LoadingState label="Memuat daftar layanan..." cards={3} />
      ) : servicesQuery.isError ? (
        <ErrorState
          message="Gagal memuat daftar layanan. Periksa koneksi lalu coba lagi."
          onRetry={() => servicesQuery.refetch()}
        />
      ) : services.length === 0 ? (
        <EmptyState
          icon={Shirt}
          title="Belum ada layanan"
          description="Tambahkan layanan pertama agar karyawan dapat mulai mencatat pesanan walk-in."
          action={<Button icon={Plus} onClick={openCreate}>Tambah layanan</Button>}
        />
      ) : (
        <div className="space-y-4">
          <div>
            <Card className="p-4 sm:p-5">
            <div className="flex flex-col gap-4">
              <div className="flex flex-col gap-3 xl:flex-row xl:items-end xl:justify-between">
                <SearchBar
                  value={search}
                  onChange={setSearch}
                  placeholder="Cari nama, keterangan, atau satuan..."
                  className="xl:max-w-md"
                />
                <div className="flex flex-wrap items-center gap-2">
                  <div role="group" aria-label="Filter status layanan" className="flex flex-wrap gap-2">
                    {STATUS_FILTERS.map((filter) => {
                      const active = statusFilter === filter.value
                      return (
                        <button
                          key={filter.value}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setStatusFilter(filter.value)}
                          className={`relative inline-flex min-h-11 items-center gap-2 overflow-hidden rounded-lg border px-3 text-sm font-semibold transition-colors ${
                            active
                              ? 'border-brand/30 text-brand-on-container'
                              : 'border-line bg-surface text-muted hover:border-control hover:text-ink'
                          }`}
                        >
                          {active ? (
                            <motion.span
                              layoutId="service-status-filter-indicator"
                              aria-hidden="true"
                              className="absolute inset-px rounded-[7px] bg-brand-container"
                              transition={stateChange}
                            />
                          ) : null}
                          <span className="relative z-10 flex items-center gap-2">
                            {filter.label}
                            <span
                              className={`rounded-md px-1.5 py-0.5 text-xs tabular-nums ${
                                active
                                  ? 'bg-surface/70 text-brand-on-container'
                                  : 'bg-surface-subtle text-muted'
                              }`}
                            >
                              {counts[filter.value]}
                            </span>
                          </span>
                        </button>
                      )
                    })}
                  </div>
                  {hasActiveFilters ? (
                    <Button variant="ghost" icon={X} onClick={resetFilters}>
                      Reset
                    </Button>
                  ) : null}
                </div>
              </div>
              <p aria-live="polite" className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-muted">
                <span>
                  Menampilkan <span className="font-semibold text-ink">{filteredServices.length}</span> dari {services.length} layanan
                </span>
                <span aria-hidden="true" className="text-line">·</span>
                <span className="inline-flex items-center gap-1.5">
                  <span aria-hidden="true" className="size-2 rounded-full bg-success" />
                  {counts.active} aktif
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span aria-hidden="true" className="size-2 rounded-full bg-muted/50" />
                  {counts.inactive} nonaktif
                </span>
              </p>
            </div>
            </Card>
          </div>

          {filteredServices.length === 0 ? (
            <div>
              <EmptyState
                icon={SearchX}
                title="Layanan tidak ditemukan"
                description="Coba kata kunci lain atau tampilkan semua status layanan."
                action={<Button variant="secondary" icon={X} onClick={resetFilters}>Reset filter</Button>}
              />
            </div>
          ) : (
            <>
              <div
                className="hidden overflow-hidden rounded-xl border border-line bg-surface xl:block"
              >
                <table className="w-full table-fixed text-left">
                  <colgroup>
                    <col />
                    <col className="w-56" />
                    <col className="w-36" />
                    <col className="w-52" />
                  </colgroup>
                  <thead className="border-b border-line bg-canvas">
                    <tr>
                      <TableHeader>Layanan</TableHeader>
                      <TableHeader>Tarif</TableHeader>
                      <TableHeader>Status</TableHeader>
                      <TableHeader className="text-right">Aksi</TableHeader>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {filteredServices.map((service) => (
                      <tr
                        key={service.id}
                        className={`transition-colors hover:bg-canvas/70 ${service.isActive ? '' : 'bg-canvas/50'}`}
                      >
                        <td className="px-5 py-4 align-top">
                          <div className="flex items-start gap-3">
                            <ServiceUnitTile unit={service.unit} size="md" />
                            <div className="min-w-0">
                              <p className="break-words font-semibold text-ink">{service.name}</p>
                              <p className="mt-1 line-clamp-2 max-w-xl text-sm leading-5 text-muted">
                                {service.description || 'Belum ada keterangan layanan.'}
                              </p>
                            </div>
                          </div>
                        </td>
                        <td className="px-5 py-4 align-top">
                          <ServicePrice price={service.price} unit={service.unit} size="md" />
                        </td>
                        <td className="px-5 py-4 align-top">
                          <ServiceStatusBadge active={service.isActive} />
                        </td>
                        <td className="px-5 py-4 text-right align-top">
                          <div className="flex justify-end gap-1">
                            <Button
                              variant="ghost"
                              icon={Pencil}
                              aria-label={`Ubah ${service.name}`}
                              onClick={() => openEdit(service)}
                            >
                              Ubah
                            </Button>
                            <Button
                              variant="dangerGhost"
                              icon={Trash2}
                              aria-label={`Hapus ${service.name}`}
                              onClick={() => setDeleting(service)}
                            >
                              Hapus
                            </Button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <ul
                aria-label="Daftar layanan"
                className="grid gap-3 sm:grid-cols-2 xl:hidden"
              >
                {filteredServices.map((service) => (
                  <li key={service.id} className="h-full">
                    <Card
                      className={`flex h-full flex-col p-4 ${
                        service.isActive ? '' : 'bg-canvas'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-3">
                        <ServiceUnitTile unit={service.unit} size="md" />
                        <ServiceStatusBadge active={service.isActive} />
                      </div>
                      <div className="mt-3 flex-1">
                        <h2 className="break-words font-bold text-ink">{service.name}</h2>
                        <p className="mt-1 line-clamp-2 text-sm leading-5 text-muted">
                          {service.description || 'Belum ada keterangan layanan.'}
                        </p>
                      </div>
                      <div className="mt-4 flex items-end justify-between gap-3 border-t border-line pt-3">
                        <div className="min-w-0">
                          <p className="text-xs text-muted">Tarif layanan</p>
                          <ServicePrice price={service.price} unit={service.unit} size="lg" className="mt-0.5" />
                        </div>
                        <div className="flex flex-wrap items-center justify-end gap-2">
                          <Button
                            variant="secondary"
                            icon={Pencil}
                            aria-label={`Ubah ${service.name}`}
                            onClick={() => openEdit(service)}
                          >
                            Ubah
                          </Button>
                          <Button
                            variant="dangerGhost"
                            icon={Trash2}
                            aria-label={`Hapus ${service.name}`}
                            onClick={() => setDeleting(service)}
                          >
                            Hapus
                          </Button>
                        </div>
                      </div>
                    </Card>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}

      <Modal
        open={Boolean(editing)}
        onClose={closeModal}
        dismissible={!mutation.isPending}
        title={editing?.id ? 'Ubah layanan' : 'Tambah layanan'}
        footer={
          <>
            <Button variant="secondary" disabled={mutation.isPending} onClick={closeModal}>
              Batal
            </Button>
            <Button
              type="submit"
              form="service-form"
              icon={editing?.id ? Save : Plus}
              loading={mutation.isPending}
            >
              Simpan
            </Button>
          </>
        }
      >
        <form id="service-form" onSubmit={submit} className="space-y-4" noValidate>
          <Field label="Nama layanan" htmlFor="service-name" required error={errors.name}>
            <Input
              id="service-name"
              autoComplete="off"
              maxLength={SERVICE_LIMITS.nameMax}
              value={form.name}
              onChange={(event) => {
                setForm((current) => ({ ...current, name: event.target.value }))
                setErrors((current) => ({ ...current, name: undefined }))
              }}
              placeholder="Mis. Cuci Setrika Kiloan"
            />
          </Field>
          <Field
            label="Keterangan"
            htmlFor="service-description"
            hint="Opsional, maksimal 1.000 karakter."
            error={errors.description}
          >
            <Textarea
              id="service-description"
              rows={3}
              maxLength={SERVICE_LIMITS.descriptionMax}
              value={form.description}
              onChange={(event) => {
                setForm((current) => ({ ...current, description: event.target.value }))
                setErrors((current) => ({ ...current, description: undefined }))
              }}
            />
          </Field>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Satuan" htmlFor="service-unit" error={errors.unit}>
              <Select
                id="service-unit"
                value={form.unit}
                onChange={(event) => {
                  setForm((current) => ({ ...current, unit: event.target.value }))
                  setErrors((current) => ({ ...current, unit: undefined }))
                }}
                options={SERVICE_UNITS.map((unit) => ({ value: unit, label: unit }))}
              />
            </Field>
            <Field
              label="Harga per satuan"
              htmlFor="service-price"
              required
              hint="Angka positif, maksimal 2 desimal. Contoh: 7000 atau 15000.50."
              error={errors.price}
            >
              <Input
                id="service-price"
                type="text"
                inputMode="decimal"
                autoComplete="off"
                value={form.price}
                onChange={(event) => {
                  setForm((current) => ({ ...current, price: event.target.value }))
                  setErrors((current) => ({ ...current, price: undefined }))
                }}
                placeholder="7000"
              />
            </Field>
          </div>
          <div className="rounded-lg border border-line bg-canvas p-3">
            <p className="text-xs font-semibold text-muted">Pratinjau kartu layanan</p>
            <div className="mt-2 rounded-lg border border-line bg-surface p-3">
              <div className="flex items-center justify-between gap-3">
                <ServiceUnitTile unit={previewUnit} size="md" />
                <ServiceStatusBadge active={form.isActive} />
              </div>
              <p className="mt-3 break-words font-semibold text-ink">
                {form.name.trim() || 'Nama layanan'}
              </p>
              <p className="mt-1 line-clamp-2 text-sm leading-5 text-muted">
                {form.description.trim() || 'Keterangan layanan akan tampil di sini.'}
              </p>
              <div className="mt-3 flex items-center justify-between gap-3 border-t border-line pt-2.5">
                <span className="text-xs font-medium text-muted">Tarif layanan</span>
                {previewPrice !== null ? (
                  <ServicePrice price={previewPrice} unit={previewUnit} size="sm" />
                ) : (
                  <span className="text-sm font-medium text-muted">Belum diisi</span>
                )}
              </div>
            </div>
          </div>
          {editing?.id ? (
            <p className="flex items-start gap-2 rounded-lg border border-line bg-canvas p-3 text-sm leading-5 text-muted">
              <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-brand" />
              <span>Perubahan tarif hanya berlaku untuk pesanan baru. Pesanan lama tetap memakai harga saat dibuat.</span>
            </p>
          ) : null}
          <label className="flex min-h-11 cursor-pointer items-start gap-3 rounded-lg border border-line bg-canvas p-3 text-sm">
            <input
              type="checkbox"
              checked={form.isActive}
              onChange={(event) => setForm((current) => ({ ...current, isActive: event.target.checked }))}
              className="mt-0.5 size-5 shrink-0 accent-brand"
            />
            <span>
              <span className="block font-semibold text-ink">Layanan aktif</span>
              <span className="mt-0.5 block leading-5 text-muted">
                Jika dimatikan, layanan tidak tersedia untuk pelanggan dan pesanan baru. Pesanan lama tidak berubah.
              </span>
            </span>
          </label>
        </form>
      </Modal>

      <Modal
        open={Boolean(deleting)}
        onClose={closeDelete}
        dismissible={!deleteMutation.isPending}
        title="Hapus layanan"
        footer={
          <>
            <Button variant="secondary" disabled={deleteMutation.isPending} onClick={closeDelete}>
              Batal
            </Button>
            <Button
              variant="danger"
              icon={Trash2}
              loading={deleteMutation.isPending}
              onClick={() => {
                if (!deleteMutation.isPending && deleting) deleteMutation.mutate(deleting)
              }}
            >
              Hapus layanan
            </Button>
          </>
        }
      >
        {deleting ? (
          <div className="space-y-3 text-sm leading-6 text-muted">
            <p>
              Layanan <span className="font-semibold text-ink">{deleting.name}</span> akan dihapus permanen dan tidak lagi tersedia untuk pesanan baru.
            </p>
            <p className="rounded-lg border border-line bg-canvas p-3">
              Layanan yang sudah pernah dipakai pada pesanan tidak dapat dihapus. Nonaktifkan layanan tersebut agar tidak tersedia untuk pelanggan dan pesanan baru.
            </p>
          </div>
        ) : null}
      </Modal>
    </>
  )
}

function TableHeader({ children, className = '' }) {
  return (
    <th
      scope="col"
      className={`whitespace-nowrap px-5 py-3 text-xs font-semibold text-muted ${className}`}
    >
      {children}
    </th>
  )
}
