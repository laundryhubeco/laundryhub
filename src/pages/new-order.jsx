import { useState } from 'react'

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate } from '@tanstack/react-router'
import { AnimatePresence, motion } from 'framer-motion'
import { ArrowLeft, ArrowRight, Check, CheckCircle2, Plus, Save, Trash2, UserPlus } from 'lucide-react'

import { createOrder, listCustomers, listServices } from '@/lib/api'
import { formatDateTime, fromDateTimeLocalValue } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import {
  addOrderItem,
  calculateOrderItemsTotal,
  formatQuantity,
  orderItemLineTotal,
  validateOrderItems,
} from '@/lib/order-items'
import { stateChange, stepVariants } from '@/lib/motion'
import { useToast } from '@/lib/toast-context'
import { errorMessage } from '@/lib/error-message'
import { ServicePrice, ServiceUnitTile } from '@/components/service-ui'
import {
  Button,
  ButtonLink,
  Card,
  EmptyState,
  ErrorState,
  Field,
  Input,
  KeyValue,
  LoadingState,
  PageHeader,
  SectionTitle,
  Select,
  Textarea,
} from '@/components/ui'

const STEPS = ['Pelanggan', 'Layanan', 'Konfirmasi']

const MODEL2_SUPPORTED_SERVICES = [
  'Bed Cover',
  'Cuci Lipat Kiloan',
  'Cuci Sepatu',
  'Cuci Setrika Kiloan',
  'Express Cuci Setrika (24 Jam)',
  'Gordyn',
  'Jaket',
  'Selimut',
  'Setrika Saja',
  'Sprei, Bantal & Guling',
  'Laundry Express',
  'Laundry Reguler',
]

export function NewOrder() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const toast = useToast()
  const [step, setStep] = useState(0)
  const [customerId, setCustomerId] = useState('')
  const [items, setItems] = useState([])
  const [serviceId, setServiceId] = useState('')
  const [quantity, setQuantity] = useState('')
  const [estimatedCompletedAt, setEstimatedCompletedAt] = useState('')
  const [notes, setNotes] = useState('')
  const [stepError, setStepError] = useState('')
  const [serviceError, setServiceError] = useState('')
  const [quantityError, setQuantityError] = useState('')

  const customersQuery = useQuery({
    queryKey: ['customers'],
    queryFn: () => listCustomers(),
    enabled: step === 0 || step === 2,
  })
  const servicesQuery = useQuery({
    queryKey: ['services'],
    queryFn: () => listServices(),
  })

  const customers = customersQuery.data ?? []
  const services = servicesQuery.data ?? []

  const mutation = useMutation({
    mutationFn: (payload) => createOrder({ data: payload }),
    onSuccess: (order) => {
      queryClient.invalidateQueries({ queryKey: ['orders'] })
      queryClient.invalidateQueries({ queryKey: ['dashboard'] })
      toast.success(`Pesanan ${order.orderCode} berhasil dibuat.`)
      navigate({ to: '/app/orders/$orderId', params: { orderId: order.id } })
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const selectedService = services.find((item) => item.id === serviceId) ?? null

  const addItem = () => {
    const service = services.find((item) => item.id === serviceId)
    if (!service) {
      setServiceError('Pilih layanan terlebih dahulu.')
      document.getElementById('order-service')?.focus()
      return
    }

    const result = addOrderItem(items, {
      serviceId: service.id,
      serviceName: service.name,
      unit: service.unit,
      unitPrice: service.price,
      quantity,
    })
    if (!result.ok) {
      if (result.field === 'service') {
        setServiceError(result.error)
        document.getElementById('order-service')?.focus()
      } else {
        setQuantityError(result.error)
        document.getElementById('order-quantity')?.focus()
      }
      return
    }

    setItems(result.items)
    setServiceId('')
    setQuantity('')
    setServiceError('')
    setQuantityError('')
    setStepError('')
  }

  const removeItem = (serviceIdToRemove) => {
    setItems((current) => current.filter((item) => item.serviceId !== serviceIdToRemove))
    setStepError('')
  }

  const total = calculateOrderItemsTotal(items)

  const predictionItems = items.map((item) => ({
    service_name: item.serviceName,
    quantity: item.quantity,
  }))

  const canPredictCompletion =
    items.length > 0 &&
    items.every((item) => MODEL2_SUPPORTED_SERVICES.includes(item.serviceName))

  const completionTimeQuery = useQuery({
    queryKey: ['completion-time', predictionItems],
    enabled: canPredictCompletion,
    retry: false,
    queryFn: async () => {
      const response = await fetch('/api/completion-time', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          items: predictionItems,
          received_at: new Date().toISOString(),
        }),
      })

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.message || 'Gagal memperkirakan waktu penyelesaian.',
        )
      }

      return result
    },
  })

  const next = () => {
    if (step === 0 && !customerId) {
      setStepError('Pilih pelanggan sebelum melanjutkan.')
      document.getElementById('order-customer')?.focus()
      return
    }
    if (step === 1 && (serviceId || quantity.trim())) {
      setStepError('Layanan yang dipilih belum ditambahkan. Klik Tambah item atau kosongkan pilihan.')
      return
    }
    if (step === 1 && items.length === 0) {
      setStepError('Tambahkan minimal satu layanan sebelum melanjutkan.')
      return
    }
    setStepError('')
    setStep((current) => Math.min(current + 1, 2))
  }

  const submit = () => {
    if (mutation.isPending) return
    const validation = validateOrderItems(items)
    if (!validation.valid) {
      setStepError(validation.error)
      return
    }

    mutation.mutate({
      customerId,
      items: items.map((item, index) => ({
        serviceId: item.serviceId,
        quantity: validation.quantities[index],
      })),
      estimatedCompletedAt: fromDateTimeLocalValue(estimatedCompletedAt),
      notes: notes || null,
    })
  }

  return (
    <>
      <PageHeader
        title="Buat pesanan"
        subtitle="Catat pesanan walk-in pelanggan."
        showBack
        onBack={() => navigate({ to: '/app/orders' })}
      />

      <div className="relative mb-6">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute left-[16.67%] right-[16.67%] top-4 h-0.5 -translate-y-1/2 overflow-hidden rounded-full bg-line"
        >
          <motion.span
            className="block h-full origin-left rounded-full bg-brand"
            initial={{ scaleX: 0 }}
            animate={{ scaleX: step / (STEPS.length - 1) }}
            transition={stateChange}
          />
        </div>
        <ol className="relative grid grid-cols-3 gap-2" aria-label="Langkah pembuatan pesanan">
          {STEPS.map((label, index) => {
            const done = index < step
            const active = index === step
            return (
              <li key={label} className="flex flex-col items-center gap-1 text-center">
                <span
                  aria-current={active ? 'step' : undefined}
                  className={`grid size-8 place-items-center rounded-full border text-sm font-bold transition-colors ${
                    done
                      ? 'border-success bg-success text-white'
                      : active
                        ? 'border-brand bg-brand text-white ring-4 ring-brand/15'
                        : 'border-line bg-surface text-muted'
                  }`}
                >
                  {done ? <Check aria-hidden="true" className="size-4" /> : index + 1}
                </span>
                <span className={`text-xs font-semibold ${done || active ? 'text-ink' : 'text-muted'}`}>
                  {label}
                </span>
              </li>
            )
          })}
        </ol>
      </div>

      <div className="grid gap-6 xl:grid-cols-3">
        <div className="space-y-4 xl:col-span-2">
          <AnimatePresence mode="wait" initial={false}>
          {step === 0 ? (
            <motion.div
              key="customer"
              variants={stepVariants}
              initial="hidden"
              animate="show"
              exit="exit"
            >
            <Card className="p-5">
              <SectionTitle>Pilih pelanggan</SectionTitle>
              {customersQuery.isLoading ? (
                <LoadingState cards={2} />
              ) : customersQuery.isError ? (
                <ErrorState message="Gagal memuat pelanggan." onRetry={() => customersQuery.refetch()} />
              ) : customers.length === 0 ? (
                <EmptyState
                  icon={UserPlus}
                  title="Belum ada pelanggan"
                  description="Buat akun pelanggan lebih dulu sebelum mencatat pesanan."
                  action={
                    <ButtonLink to="/app/customers/new" icon={UserPlus}>
                      Buat akun pelanggan
                    </ButtonLink>
                  }
                />
              ) : (
                <Field label="Pelanggan" htmlFor="order-customer" required error={step === 0 ? stepError : undefined}>
                  <Select
                    id="order-customer"
                    value={customerId}
                    onChange={(event) => {
                      setCustomerId(event.target.value)
                      setStepError('')
                    }}
                    placeholder="Pilih pelanggan"
                    options={customers.map((customer) => ({
                      value: customer.id,
                      label: `${customer.full_name}${customer.phone ? ` · ${customer.phone}` : ''}`,
                    }))}
                  />
                </Field>
              )}
              <div className="mt-5 border-t border-line pt-4">
                <Link
                  to="/app/customers/new"
                  className="inline-flex min-h-11 items-center gap-2 rounded-lg px-2 text-sm font-semibold text-brand hover:bg-brand-container hover:text-brand-on-container"
                >
                  <UserPlus aria-hidden="true" className="size-5" />
                  Pelanggan belum punya akun? Buat di sini
                </Link>
              </div>
            </Card>
            </motion.div>
          ) : null}

          {step === 1 ? (
            <motion.div
              key="services"
              variants={stepVariants}
              initial="hidden"
              animate="show"
              exit="exit"
            >
            <Card className="p-5">
              <SectionTitle>Tambah layanan</SectionTitle>
              {servicesQuery.isLoading ? (
                <LoadingState label="Memuat daftar layanan..." cards={2} />
              ) : servicesQuery.isError ? (
                <ErrorState message="Gagal memuat daftar layanan." onRetry={() => servicesQuery.refetch()} />
              ) : services.length === 0 ? (
                <EmptyState
                  title="Belum ada layanan aktif"
                  description="Owner belum menambahkan layanan aktif. Hubungi owner untuk menambahkannya."
                />
              ) : (
                <div className="space-y-4">
                  <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_10rem_auto] md:items-start">
                    <Field label="Layanan" htmlFor="order-service" required error={serviceError}>
                      <Select
                        id="order-service"
                        value={serviceId}
                        onChange={(event) => {
                          setServiceId(event.target.value)
                          setServiceError('')
                          setStepError('')
                        }}
                        placeholder="Pilih layanan"
                        options={services.map((service) => ({
                          value: service.id,
                          label: `${service.name} · ${formatRupiah(service.price)}/${service.unit}`,
                        }))}
                      />
                    </Field>
                    <Field label="Jumlah" htmlFor="order-quantity" required error={quantityError}>
                      <Input
                        id="order-quantity"
                        type="number"
                        inputMode="decimal"
                        min="0.01"
                        max="100000"
                        step="0.01"
                        value={quantity}
                        onChange={(event) => {
                          setQuantity(event.target.value)
                          setQuantityError('')
                          setStepError('')
                        }}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter') {
                            event.preventDefault()
                            addItem()
                          }
                        }}
                        placeholder="0"
                      />
                    </Field>
                    <Button
                      variant="secondary"
                      icon={Plus}
                      className="w-full md:mt-[26px] md:w-auto"
                      onClick={addItem}
                    >
                      Tambah item
                    </Button>
                  </div>

                  {selectedService ? (
                    <motion.div
                      key={selectedService.id}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={stateChange}
                      className="rounded-lg border border-line bg-canvas p-3"
                    >
                      <div className="flex items-start gap-3">
                        <ServiceUnitTile unit={selectedService.unit} size="md" />
                        <div className="min-w-0 flex-1">
                          <p className="break-words font-semibold text-ink">{selectedService.name}</p>
                          <p className="mt-0.5 line-clamp-2 text-sm leading-5 text-muted">
                            {selectedService.description || 'Belum ada keterangan layanan.'}
                          </p>
                        </div>
                      </div>
                      <div className="mt-2.5 flex items-center justify-between gap-3 border-t border-line pt-2.5">
                        <span className="text-xs font-medium text-muted">Tarif satuan</span>
                        <ServicePrice
                          price={selectedService.price}
                          unit={selectedService.unit}
                          size="sm"
                        />
                      </div>
                    </motion.div>
                  ) : (
                    <p className="text-sm text-muted">
                      Pilih layanan untuk melihat keterangan dan tarif per satuan.
                    </p>
                  )}
                </div>
              )}

              <div className="mt-5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-ink">Item pesanan</h3>
                  {items.length > 0 ? (
                    <p className="text-sm text-muted">
                      {items.length} layanan <span aria-hidden="true">·</span> Total{' '}
                      <span className="font-bold tabular-nums text-ink">{formatRupiah(total)}</span>
                    </p>
                  ) : null}
                </div>
                {items.length === 0 ? (
                  <p className="rounded-lg border border-line bg-canvas p-4 text-center text-sm text-muted">
                    {servicesQuery.isLoading
                      ? 'Sedang memuat daftar layanan...'
                      : servicesQuery.isError || services.length === 0
                        ? 'Belum ada layanan aktif yang dapat ditambahkan. Minta owner menambahkan layanan lebih dulu.'
                        : 'Belum ada layanan. Pilih layanan, isi jumlah, lalu klik Tambah item.'}
                  </p>
                ) : (
                  <motion.ul
                    layout
                    className="divide-y divide-line overflow-hidden rounded-lg border border-line"
                  >
                    <AnimatePresence>
                      {items.map((item) => (
                        <motion.li
                          key={item.serviceId}
                          layout
                          initial={{ opacity: 0, y: 6 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0, x: -12 }}
                          transition={stateChange}
                          className="flex flex-wrap items-center justify-between gap-2 p-3"
                        >
                          <div className="flex min-w-0 flex-1 items-start gap-3">
                            <ServiceUnitTile unit={item.unit} size="sm" />
                            <div className="min-w-0 flex-1">
                              <p className="break-words font-semibold text-ink">{item.serviceName}</p>
                              <p className="mt-0.5 text-sm text-muted">
                                {formatQuantity(item.quantity)} {item.unit} ×{' '}
                                {formatRupiah(item.unitPrice)}/{item.unit}
                              </p>
                            </div>
                          </div>
                          <div className="flex shrink-0 items-center gap-1">
                            <p className="font-bold tabular-nums text-ink">
                              {formatRupiah(orderItemLineTotal(item))}
                            </p>
                            <Button
                              variant="ghost"
                              icon={Trash2}
                              aria-label={`Hapus ${item.serviceName}`}
                              onClick={() => removeItem(item.serviceId)}
                            />
                          </div>
                        </motion.li>
                      ))}
                    </AnimatePresence>
                  </motion.ul>
                )}
                {stepError ? (
                  <motion.p
                    role="alert"
                    initial={{ opacity: 0, y: -4 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={stateChange}
                    className="text-sm font-medium text-danger"
                  >
                    {stepError}
                  </motion.p>
                ) : null}
              </div>

              <div className="mt-5 space-y-4 border-t border-line pt-5">
                <Field label="Estimasi selesai" htmlFor="new-estimate" hint="Opsional">
                  <Input
                    id="new-estimate"
                    type="datetime-local"
                    value={estimatedCompletedAt}
                    onChange={(event) => setEstimatedCompletedAt(event.target.value)}
                  />
                </Field>
                {items.length > 0 ? (
                  <div className="rounded-lg border border-line bg-canvas p-4">
                    <p className="font-semibold text-ink">
                      Perkiraan waktu penyelesaian
                    </p>

                    {canPredictCompletion ? (
                      completionTimeQuery.isLoading ? (
                        <p className="mt-2 text-sm text-muted">
                          Sedang menghitung perkiraan...
                        </p>
                      ) : completionTimeQuery.isError ? (
                        <p role="alert" className="mt-2 text-sm text-danger">
                          {completionTimeQuery.error.message}
                        </p>
                      ) : completionTimeQuery.data?.out_of_range ? (
                        <div className="mt-2">
                          <p className="text-sm font-semibold text-danger">
                            Jumlah di luar data, perkiraan tidak tersedia.
                          </p>
                          {completionTimeQuery.data.warnings?.map((warning) => (
                            <p key={warning} className="mt-1 text-xs text-danger">
                              {warning}
                            </p>
                          ))}
                          <p className="mt-2 text-xs text-muted">
                            Konfirmasi estimasi waktu ke pemilik laundry.
                          </p>
                        </div>
                      ) : completionTimeQuery.data ? (
                        <div className="mt-2">
                          <p className="mt-1 text-xl font-bold tracking-tight text-ink">
                            Sekitar{' '}
                            {Math.round(
                              completionTimeQuery.data.predicted_hours,
                            ).toLocaleString('id-ID')}{' '}
                            jam
                          </p>
                          <p className="text-sm text-muted">
                            Kemungkinan besar antara{' '}
                            {Math.round(
                              completionTimeQuery.data.range_80_hours[0],
                            ).toLocaleString('id-ID')}{' '}
                            dan{' '}
                            {Math.round(
                              completionTimeQuery.data.range_80_hours[1],
                            ).toLocaleString('id-ID')}{' '}
                            jam (sekitar{' '}
                            {completionTimeQuery.data.predicted_days.toLocaleString(
                              'id-ID',
                              { maximumFractionDigits: 1 },
                            )}{' '}
                            hari)
                          </p>
                          {completionTimeQuery.data.warnings?.map((warning) => (
                            <p key={warning} className="mt-2 text-xs font-medium text-danger">
                              {warning}
                            </p>
                          ))}
                          {completionTimeQuery.data.items?.some((item) => item.capacity_extra_hours > 0) ? (
                            <p className="mt-2 text-xs text-muted">
                              Termasuk tambahan waktu untuk jumlah besar (asumsi kapasitas).
                            </p>
                          ) : null}
                          {completionTimeQuery.data.validated_by_data === false ? (
                            <div className="mt-3 rounded-md border border-danger/40 bg-danger/5 p-3 text-xs text-danger">
                              <p className="font-semibold">
                                Pesanan lebih dari satu layanan
                                {(() => {
                                  const longestItem = [...(completionTimeQuery.data.items ?? [])].sort(
                                    (a, b) => b.predicted_hours - a.predicted_hours,
                                  )[0]
                                  return longestItem
                                    ? ` (layanan terlama: ${longestItem.service_name})`
                                    : ''
                                })()}
                              </p>
                              <p className="mt-1">
                                Perkiraan mengikuti layanan yang paling lama (asumsi: semua item dikerjakan bersamaan dan diserahkan sekaligus). Jika dikerjakan bergantian, waktu bisa lebih lama.
                              </p>
                            </div>
                          ) : null}
                          <p className="mt-2 text-xs text-muted">
                            Perkiraan berdasarkan data simulasi, bukan jaminan
                            waktu penyelesaian.
                          </p>
                        </div>
                      ) : null
                    ) : (
                      <p className="mt-2 text-sm text-muted">
                        Salah satu layanan belum didukung oleh model perkiraan.
                      </p>
                    )}
                  </div>
                ) : null}
                <Field label="Catatan" htmlFor="new-notes" hint="Opsional">
                  <Textarea
                    id="new-notes"
                    rows={3}
                    maxLength={1000}
                    value={notes}
                    onChange={(event) => setNotes(event.target.value)}
                    placeholder="Misal: jangan gunakan pelembut"
                  />
                </Field>
              </div>
            </Card>
            </motion.div>
          ) : null}

          {step === 2 ? (
            <motion.div
              key="confirmation"
              variants={stepVariants}
              initial="hidden"
              animate="show"
              exit="exit"
            >
            <Card className="p-5">
              <SectionTitle>Periksa pesanan</SectionTitle>
              <dl>
                <KeyValue
                  label="Pelanggan"
                  value={customers.find((customer) => customer.id === customerId)?.full_name ?? 'Belum dipilih'}
                />
                <KeyValue label="Jumlah layanan" value={items.length} />
                <KeyValue
                  label="Estimasi selesai"
                  value={
                    estimatedCompletedAt
                      ? formatDateTime(fromDateTimeLocalValue(estimatedCompletedAt))
                      : 'Tidak diisi'
                  }
                />
              </dl>
              <div className="mt-4 border-t border-line pt-4">
                <ul className="divide-y divide-line">
                  {items.map((item) => (
                    <li key={item.serviceId} className="flex flex-wrap items-start justify-between gap-2 py-2.5">
                      <div className="flex min-w-0 flex-1 items-start gap-2.5">
                        <ServiceUnitTile unit={item.unit} size="sm" />
                        <div className="min-w-0">
                          <p className="break-words text-sm font-semibold text-ink">{item.serviceName}</p>
                          <p className="mt-0.5 text-sm text-muted">
                            {formatQuantity(item.quantity)} {item.unit} × {formatRupiah(item.unitPrice)}/{item.unit}
                          </p>
                        </div>
                      </div>
                      <p className="shrink-0 text-sm font-bold tabular-nums text-ink">
                        {formatRupiah(orderItemLineTotal(item))}
                      </p>
                    </li>
                  ))}
                </ul>
                <div className="mt-3 flex items-center justify-between gap-3 rounded-lg border border-brand/20 bg-brand-container px-3 py-3">
                  <p className="font-semibold text-brand-on-container">Total pesanan</p>
                  <p className="text-lg font-bold tabular-nums text-brand-on-container">{formatRupiah(total)}</p>
                </div>
              </div>
              {notes ? (
                <p className="mt-4 break-words rounded-lg bg-canvas p-3 text-sm text-muted">Catatan: {notes}</p>
              ) : null}
            </Card>
            </motion.div>
          ) : null}
          </AnimatePresence>

          <div className="flex items-center justify-between gap-3">
            <Button
              variant="secondary"
              icon={ArrowLeft}
              className="flex-1 sm:flex-none"
              disabled={step === 0}
              onClick={() => {
                setStepError('')
                setStep((current) => Math.max(current - 1, 0))
              }}
            >
              Kembali
            </Button>
            {step < 2 ? (
              <Button icon={ArrowRight} className="flex-1 sm:flex-none" onClick={next}>
                Lanjut
              </Button>
            ) : (
              <Button icon={Save} className="flex-1 sm:flex-none" loading={mutation.isPending} onClick={submit}>
                Simpan pesanan
              </Button>
            )}
          </div>
        </div>

        <Card className="h-fit p-5 xl:sticky xl:top-24">
          <SectionTitle>Ringkasan</SectionTitle>
          <dl>
            <KeyValue label="Pelanggan" value={customers.find((c) => c.id === customerId)?.full_name ?? 'Belum dipilih'} />
            <KeyValue label="Layanan" value={items.length} />
            <KeyValue label="Total" value={formatRupiah(total)} strong />
          </dl>
          <p className="mt-4 flex items-start gap-2 rounded-lg bg-brand-container p-3 text-sm text-brand-on-container">
            <CheckCircle2 aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
            Harga diambil dari data layanan saat pesanan disimpan.
          </p>
        </Card>
      </div>
    </>
  )
}
