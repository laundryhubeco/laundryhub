import { useState } from 'react'

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useParams } from '@tanstack/react-router'
import { AnimatePresence, motion } from 'framer-motion'
import {
  CheckCircle2,
  CircleAlert,
  CircleCheck,
  CreditCard,
  FlaskConical,
  Lock,
  Plus,
  ReceiptText,
  RefreshCw,
  Save,
  Trash2,
  TriangleAlert,
  Truck,
} from 'lucide-react'

import {
  getOrder,
  getLateOrderPrediction,
  listCustomers,
  listServices,
  recordPayment,
  updateOrderDetails,
  updateOrderStatus,
} from '@/lib/api'
import { useAuth } from '@/lib/auth-context'
import {
  ORDER_STATUSES,
  ORDER_STATUS_LABELS,
  PAYMENT_METHODS,
  PAYMENT_METHOD_LABELS,
} from '@/lib/constants'
import { formatDateTime, fromDateTimeLocalValue, toDateTimeLocalValue } from '@/lib/format'
import { formatRupiah } from '@/lib/money'
import { stateChange } from '@/lib/motion'
import {
  addOrderItem,
  calculateOrderItemsTotal,
  formatQuantity,
  orderItemLineTotal,
  validateOrderItems,
} from '@/lib/order-items'
import { useToast } from '@/lib/toast-context'
import { errorMessage } from '@/lib/error-message'
import { ServicePrice, ServiceUnitTile } from '@/components/service-ui'
import {
  Badge,
  Button,
  Card,
  ErrorState,
  Field,
  Input,
  KeyValue,
  LoadingState,
  Modal,
  PageHeader,
  PaymentBadge,
  PaymentMethodLabel,
  SectionTitle,
  SegmentedTabs,
  Select,
  StatusBadge,
  StatusSteps,
  Textarea,
  Timeline,
} from '@/components/ui'

export function OrderDetail({ orderId }) {
  const { profile } = useAuth()
  const isOwner = profile?.role === 'owner'
  const canEdit = profile?.role === 'employee'
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const toast = useToast()
  const [tab, setTab] = useState('detail')

  const orderQuery = useQuery({
    queryKey: ['order', orderId],
    queryFn: () => getOrder({ data: { id: orderId } }),
  })

  const lateRiskQuery = useQuery({
    queryKey: ['late-order-prediction', orderId],
    queryFn: () => getLateOrderPrediction({ data: { id: orderId } }),
    enabled: Boolean(orderQuery.data?.id),
    retry: false,
  })

  const refresh = () => {
    queryClient.invalidateQueries({ queryKey: ['order', orderId] })
    queryClient.invalidateQueries({ queryKey: ['orders'] })
    queryClient.invalidateQueries({ queryKey: ['dashboard'] })
  }

  const statusMutation = useMutation({
    mutationFn: (status) => updateOrderStatus({ data: { orderId, status } }),
    onSuccess: () => {
      refresh()
      toast.success('Status pesanan diperbarui')
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  if (orderQuery.isLoading) {
    return (
      <>
        <PageHeader title="Detail pesanan" showBack onBack={() => navigate({ to: '/app/orders' })} />
        <LoadingState label="Memuat detail pesanan…" cards={2} />
      </>
    )
  }

  if (orderQuery.isError) {
    return (
      <>
        <PageHeader title="Detail pesanan" showBack onBack={() => navigate({ to: '/app/orders' })} />
        <ErrorState message="Gagal memuat pesanan." onRetry={() => orderQuery.refetch()} />
      </>
    )
  }

  const order = orderQuery.data
  const nextStatus = ORDER_STATUSES[ORDER_STATUSES.indexOf(order.status) + 1]

  return (
    <>
      <PageHeader
        title={order.orderCode}
        subtitle={`Diterima ${formatDateTime(order.receivedAt)}`}
        showBack
        onBack={() => navigate({ to: '/app/orders' })}
        action={
          <div className="flex flex-wrap gap-2">
            <StatusBadge status={order.status} size="compact" />
            <PaymentBadge status={order.paymentSummary.status} size="compact" />
          </div>
        }
      />

      <Card className="mb-6 p-4 sm:p-5">
        <StatusSteps current={order.status} />
        {canEdit && nextStatus ? (
          <div className="mt-5 border-t border-line pt-4">
            <Button
              icon={Truck}
              loading={statusMutation.isPending}
              onClick={() => statusMutation.mutate(nextStatus)}
            >
              Lanjut ke {ORDER_STATUS_LABELS[nextStatus]}
            </Button>
            <p className="mt-2 text-sm text-muted">
              Status hanya bisa maju satu langkah. Setiap perubahan tercatat di riwayat.
            </p>
          </div>
        ) : null}
      </Card>

      <Card className="mb-6 p-4 sm:p-5">
        <SectionTitle action={<Badge tone="neutral" icon={FlaskConical}>Eksperimental</Badge>}>
          Risiko keterlambatan (Model 3)
        </SectionTitle>

        {lateRiskQuery.isLoading ? (
          <p className="text-sm text-muted">Menghitung estimasi risiko...</p>
        ) : lateRiskQuery.isError ? (
          <p className="text-sm text-muted">
            Prediksi belum tersedia. {errorMessage(lateRiskQuery.error)}
          </p>
        ) : (
          (() => {
            const risk =
              {
                high: { label: 'Risiko tinggi', tone: 'danger', icon: TriangleAlert },
                medium: { label: 'Risiko sedang', tone: 'warning', icon: CircleAlert },
                low: { label: 'Risiko rendah', tone: 'success', icon: CircleCheck },
              }[lateRiskQuery.data.risk_tier] ?? {
                label: `Risiko ${lateRiskQuery.data.risk_tier}`,
                tone: 'neutral',
                icon: CircleAlert,
              }
            return (
              <>
                <div className="flex flex-wrap items-center gap-3">
                  <p className="text-3xl font-bold text-ink">
                    {lateRiskQuery.data.late_probability_percent.toFixed(2)}%
                  </p>
                  <Badge tone={risk.tone} icon={risk.icon}>{risk.label}</Badge>
                </div>
                <p className="mt-2 text-sm text-muted">
                  Estimasi probabilitas pesanan selesai melewati waktu estimasi.
                  Bukan kepastian keterlambatan.
                </p>
              </>
            )
          })()
        )}

        <p className="mt-3 border-t border-line pt-3 text-xs text-muted">
          Model masih eksperimental. Evaluasi data uji menghasilkan ROC-AUC
          0,485 dan lift 1,015, sehingga hasil belum cukup kuat untuk menjadi
          dasar tunggal keputusan operasional.
        </p>
      </Card>

      {canEdit ? (
        <>
          <SegmentedTabs
            label="Bagian detail pesanan"
            value={tab}
            onChange={setTab}
            tabs={[
              { value: 'detail', label: 'Detail' },
              { value: 'status', label: 'Riwayat' },
              { value: 'payment', label: 'Pembayaran' },
            ]}
          />
          <div className="mt-6">
            <AnimatePresence mode="wait" initial={false}>
              <motion.div
                key={tab}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={stateChange}
              >
                {tab === 'detail' ? (
                  <StaffDetailTab
                    key={`${order.id}-${order.updatedAt}`}
                    order={order}
                    refresh={refresh}
                  />
                ) : tab === 'status' ? (
                  <HistoryTab order={order} />
                ) : (
                  <PaymentTab order={order} refresh={refresh} isStaff />
                )}
              </motion.div>
            </AnimatePresence>
          </div>
        </>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <ReadOnlyDetail order={order} showStaffInfo={isOwner} />
          <div className="space-y-6">
            <HistoryTab order={order} />
            <PaymentTab order={order} isStaff={false} />
          </div>
        </div>
      )}
    </>
  )
}

/* -------------------------------------------------------------------------- */
/* Ringkasan & riwayat                                                        */
/* -------------------------------------------------------------------------- */

function ReadOnlyDetail({ order, showStaffInfo = false }) {
  return (
    <Card className="p-5">
      <SectionTitle>Rincian pesanan</SectionTitle>
      <dl>
        <KeyValue label="Kode pesanan" value={order.orderCode} />
        {showStaffInfo ? <KeyValue label="Pelanggan" value={order.customerName ?? 'Belum diisi'} /> : null}
        {showStaffInfo ? <KeyValue label="Karyawan" value={order.employeeName ?? 'Belum diisi'} /> : null}
        <KeyValue label="Diterima" value={formatDateTime(order.receivedAt)} />
        <KeyValue label="Estimasi selesai" value={formatDateTime(order.estimatedCompletedAt)} />
        <KeyValue label="Selesai" value={formatDateTime(order.completedAt)} />
        {order.notes ? <KeyValue label="Catatan" value={order.notes} /> : null}
      </dl>
      <div className="mt-4 border-t border-line pt-4">
        <p className="mb-2 font-bold text-ink">Layanan</p>
        <ul className="divide-y divide-line">
          {order.items.map((item) => (
            <li key={item.id} className="flex items-start justify-between gap-3 py-2.5">
              <div className="flex min-w-0 items-start gap-2.5">
                <ServiceUnitTile unit={item.unit} size="sm" />
                <div className="min-w-0">
                  <p className="break-words font-semibold text-ink">{item.serviceName}</p>
                  <p className="mt-0.5 text-sm text-muted">
                    {item.quantity} {item.unit} × {formatRupiah(item.unitPrice)}
                  </p>
                </div>
              </div>
              <p className="shrink-0 font-bold tabular-nums text-ink">{formatRupiah(item.lineTotal)}</p>
            </li>
          ))}
        </ul>
      </div>
    </Card>
  )
}

function HistoryTab({ order }) {
  const items = order.statusHistory.map((entry) => ({
    status: entry.status,
    label: ORDER_STATUS_LABELS[entry.status] ?? entry.status,
    time: entry.changed_at,
    note: entry.note,
    done: true,
  }))

  return (
    <Card className="p-5">
      <SectionTitle>Riwayat status</SectionTitle>
      {items.length === 0 ? (
        <p className="py-6 text-center text-sm text-muted">Belum ada riwayat status.</p>
      ) : (
        <Timeline items={items} />
      )}
    </Card>
  )
}

/* -------------------------------------------------------------------------- */
/* Detail staff (editable)                                                    */
/* -------------------------------------------------------------------------- */

function StaffDetailTab({ order, refresh }) {
  const queryClient = useQueryClient()
  const toast = useToast()
  const { data: customers } = useQuery({
    queryKey: ['customers'],
    queryFn: () => listCustomers(),
    enabled: order.status !== 'completed',
  })
  const {
    data: services,
    isLoading: servicesLoading,
    isError: servicesError,
    refetch: refetchServices,
  } = useQuery({
    queryKey: ['services'],
    queryFn: () => listServices(),
    enabled: order.status !== 'completed',
  })

  const [form, setForm] = useState(() => ({
    customerId: order.customerId,
    estimatedCompletedAt: toDateTimeLocalValue(order.estimatedCompletedAt),
    notes: order.notes ?? '',
    items: order.items.map((item) => ({
      serviceId: item.serviceId,
      serviceName: item.serviceName,
      unit: item.unit,
      quantity: String(item.quantity),
      unitPrice: item.unitPrice,
    })),
  }))
  const [itemErrors, setItemErrors] = useState({})
  const [itemsError, setItemsError] = useState('')
  const [newServiceId, setNewServiceId] = useState('')
  const [newQuantity, setNewQuantity] = useState('')
  const [newItemErrors, setNewItemErrors] = useState({ service: '', quantity: '' })

  const updateMutation = useMutation({
    mutationFn: (payload) => updateOrderDetails({ data: payload }),
    onSuccess: () => {
      refresh()
      queryClient.invalidateQueries({ queryKey: ['customers'] })
      toast.success('Detail pesanan diperbarui.')
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const locked = order.status === 'completed'
  const paymentsLocked = order.paymentSummary.paidAmount > 0
  const itemsEditable = !locked && !paymentsLocked

  const customerOptions = (() => {
    const base = (customers ?? []).map((customer) => ({
      value: customer.id,
      label: `${customer.full_name}${customer.phone ? ` · ${customer.phone}` : ''}`,
    }))
    if (form.customerId && !base.some((option) => option.value === form.customerId)) {
      base.unshift({
        value: form.customerId,
        label: order.customerName ?? 'Pelanggan',
      })
    }
    return base
  })()

  const selectedNewService = (services ?? []).find((item) => item.id === newServiceId) ?? null

  const clearItemError = (serviceId) => {
    setItemErrors((current) => {
      if (!(serviceId in current)) return current
      const next = { ...current }
      delete next[serviceId]
      return next
    })
  }

  const addItem = () => {
    const service = (services ?? []).find((item) => item.id === newServiceId)
    if (!service) {
      setNewItemErrors({ service: 'Pilih layanan terlebih dahulu.', quantity: '' })
      document.getElementById('new-order-service')?.focus()
      return
    }

    const result = addOrderItem(form.items, {
      serviceId: service.id,
      serviceName: service.name,
      unit: service.unit,
      unitPrice: service.price,
      quantity: newQuantity,
    })
    if (!result.ok) {
      if (result.field === 'service') {
        setNewItemErrors({ service: result.error, quantity: '' })
        document.getElementById('new-order-service')?.focus()
      } else if (result.field === 'quantity') {
        setNewItemErrors({ service: '', quantity: result.error })
        document.getElementById('new-order-quantity')?.focus()
      } else {
        setItemsError(result.error)
      }
      return
    }

    setForm((current) => ({
      ...current,
      items: result.items.map((item) => ({
        ...item,
        quantity: String(item.quantity),
      })),
    }))
    clearItemError(service.id)
    setItemsError('')
    setNewServiceId('')
    setNewQuantity('')
    setNewItemErrors({ service: '', quantity: '' })
  }

  const changeQuantity = (index, value) => {
    const serviceId = form.items[index]?.serviceId
    setForm((current) => ({
      ...current,
      items: current.items.map((item, itemIndex) =>
        itemIndex === index ? { ...item, quantity: value } : item,
      ),
    }))
    if (serviceId) clearItemError(serviceId)
    setItemsError('')
  }

  const removeItem = (index) => {
    const removed = form.items[index]
    const remaining = form.items.filter((_, itemIndex) => itemIndex !== index)
    setForm((current) => ({
      ...current,
      items: current.items.filter((_, itemIndex) => itemIndex !== index),
    }))
    if (removed) clearItemError(removed.serviceId)
    setItemsError(
      remaining.length === 0
        ? 'Pesanan harus memiliki minimal satu layanan.'
        : '',
    )
  }

  const total = calculateOrderItemsTotal(form.items)

  const save = () => {
    if (updateMutation.isPending) return

    const validation = validateOrderItems(form.items)
    if (!validation.valid) {
      const nextItemErrors = {}
      form.items.forEach((item, index) => {
        if (validation.itemErrors[index]) {
          nextItemErrors[item.serviceId] = validation.itemErrors[index]
        }
      })
      setItemErrors(nextItemErrors)
      setItemsError(validation.error)

      const firstInvalidIndex = validation.itemErrors.findIndex(Boolean)
      if (firstInvalidIndex !== -1) {
        document
          .getElementById(`order-item-quantity-${form.items[firstInvalidIndex].serviceId}`)
          ?.focus()
      }
      return
    }

    setItemErrors({})
    setItemsError('')

    const originalItems = order.items.map((item) => ({
      serviceId: item.serviceId,
      quantity: item.quantity,
    }))
    const currentItems = form.items.map((item, index) => ({
      serviceId: item.serviceId,
      quantity: validation.quantities[index],
    }))
    const itemsChanged = JSON.stringify(originalItems) !== JSON.stringify(currentItems)

    updateMutation.mutate({
      orderId: order.id,
      customerId: form.customerId,
      estimatedCompletedAt: fromDateTimeLocalValue(form.estimatedCompletedAt),
      notes: form.notes,
      ...(itemsChanged
        ? {
            items: currentItems,
          }
        : {}),
    })
  }

  return (
    <div className="grid gap-6 xl:grid-cols-3">
      <Card className="p-5 xl:col-span-2">
        <SectionTitle>Informasi pesanan</SectionTitle>
        {locked ? (
          <p className="mb-4 flex items-start gap-2 rounded-lg bg-success-container p-3 text-sm font-semibold text-success-on-container">
            <CheckCircle2 aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
            Pesanan sudah selesai. Detail tidak dapat diubah.
          </p>
        ) : null}
        {paymentsLocked && !locked ? (
          <p className="mb-4 flex items-start gap-2 rounded-lg bg-warning-container p-3 text-sm font-semibold text-warning-on-container">
            <Lock aria-hidden="true" className="mt-0.5 size-4 shrink-0" />
            Pembayaran sudah tercatat. Layanan dan total pesanan dikunci agar nominal pembayaran tetap konsisten. Pelanggan, estimasi selesai, dan catatan masih dapat diubah.
          </p>
        ) : null}
        <div className="space-y-4">
          <Field label="Pelanggan" htmlFor="edit-customer">
            <Select
              id="edit-customer"
              value={form.customerId}
              disabled={locked}
              onChange={(event) =>
                setForm((current) => ({ ...current, customerId: event.target.value }))
              }
              options={customerOptions}
            />
          </Field>
          <Field label="Estimasi selesai" htmlFor="edit-estimate" hint="Opsional">
            <Input
              id="edit-estimate"
              type="datetime-local"
              value={form.estimatedCompletedAt}
              disabled={locked}
              onChange={(event) =>
                setForm((current) => ({
                  ...current,
                  estimatedCompletedAt: event.target.value,
                }))
              }
            />
          </Field>
          <Field label="Catatan" htmlFor="edit-notes" hint="Opsional">
            <Textarea
              id="edit-notes"
              maxLength={1000}
              value={form.notes}
              disabled={locked}
              onChange={(event) =>
                setForm((current) => ({ ...current, notes: event.target.value }))
              }
              placeholder="Catatan khusus untuk pesanan ini"
            />
          </Field>
        </div>

        <div className="mt-6 border-t border-line pt-5">
          <SectionTitle>Layanan</SectionTitle>
          {!itemsEditable ? (
            <p className="mb-3 text-sm text-muted">
              {locked
                ? 'Layanan terkunci karena pesanan sudah selesai.'
                : 'Layanan dan total dikunci karena pembayaran sudah tercatat. Pelanggan, estimasi selesai, dan catatan tetap dapat diubah.'}
            </p>
          ) : (
            <p className="mb-3 text-sm text-muted">
              Ubah jumlah atau tambahkan layanan aktif. Total pesanan dihitung ulang otomatis.
            </p>
          )}
          {itemsError ? (
            <p role="alert" className="mb-3 rounded-lg border border-danger/30 bg-danger-container p-3 text-sm font-medium text-danger-on-container">
              {itemsError}
            </p>
          ) : null}
          {form.items.length === 0 ? (
            <p className="rounded-lg border border-line bg-canvas p-4 text-center text-sm text-muted">
              Belum ada layanan pada pesanan ini.
            </p>
          ) : (
            <motion.ul layout className="space-y-3">
              <AnimatePresence>
                {form.items.map((item, index) => {
                  const error = itemErrors[item.serviceId]
                  return (
                    <motion.li
                      key={item.serviceId}
                      layout
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, x: -12 }}
                      transition={stateChange}
                      className="rounded-lg border border-line bg-surface p-3"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="flex min-w-0 flex-1 items-start gap-2.5">
                          <ServiceUnitTile unit={item.unit} size="sm" />
                          <div className="min-w-0 flex-1">
                            <p className="break-words font-semibold text-ink">{item.serviceName}</p>
                            <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-sm text-muted">
                              <ServicePrice price={item.unitPrice} unit={item.unit} size="sm" />
                            </div>
                          </div>
                        </div>
                        <div className="flex shrink-0 items-center gap-1">
                          <p className="font-bold tabular-nums text-ink">
                            {formatRupiah(orderItemLineTotal(item))}
                          </p>
                          {itemsEditable ? (
                            <Button
                              variant="ghost"
                              icon={Trash2}
                              aria-label={`Hapus ${item.serviceName}`}
                              onClick={() => removeItem(index)}
                            />
                          ) : null}
                        </div>
                      </div>
                      <div className="mt-3 flex flex-wrap items-end justify-between gap-3 border-t border-line pt-3">
                        <div className="w-36 max-w-full">
                          <Field
                            label="Jumlah"
                            htmlFor={`order-item-quantity-${item.serviceId}`}
                            error={error}
                          >
                            <Input
                              id={`order-item-quantity-${item.serviceId}`}
                              aria-label={`Jumlah ${item.serviceName}`}
                              type="number"
                              inputMode="decimal"
                              min="0.01"
                              max="100000"
                              step="0.01"
                              value={item.quantity}
                              disabled={!itemsEditable}
                              onChange={(event) => changeQuantity(index, event.target.value)}
                            />
                          </Field>
                        </div>
                        <p className="text-sm text-muted">
                          {item.quantity === ''
                            ? `Satuan: ${item.unit}`
                            : `${formatQuantity(item.quantity)} ${item.unit}`}
                        </p>
                      </div>
                    </motion.li>
                  )
                })}
              </AnimatePresence>
            </motion.ul>
          )}

          {itemsEditable ? (
            <div className="mt-4 rounded-lg border border-line bg-canvas p-3">
              <p className="text-sm font-semibold text-ink">Tambah layanan</p>
              <p className="mt-0.5 text-sm text-muted">
                Pilih layanan aktif. Jika layanan sudah ada di pesanan, jumlahnya akan digabung.
              </p>

              {servicesLoading ? (
                <p role="status" className="mt-3 text-sm text-muted">
                  Memuat daftar layanan...
                </p>
              ) : servicesError ? (
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-surface p-3">
                  <p role="alert" className="text-sm font-medium text-danger">
                    Gagal memuat daftar layanan aktif.
                  </p>
                  <Button variant="secondary" icon={RefreshCw} onClick={() => refetchServices()}>
                    Ulangi
                  </Button>
                </div>
              ) : (services ?? []).length === 0 ? (
                <p className="mt-3 rounded-lg border border-line bg-surface p-3 text-sm text-muted">
                  Belum ada layanan aktif. Owner perlu menambahkan atau mengaktifkan layanan.
                </p>
              ) : (
                <>
                  <div className="mt-3 grid gap-3 sm:grid-cols-[minmax(0,1fr)_8.5rem_auto] sm:items-start">
                    <Field label="Layanan" htmlFor="new-order-service" error={newItemErrors.service}>
                      <Select
                        id="new-order-service"
                        value={newServiceId}
                        onChange={(event) => {
                          setNewServiceId(event.target.value)
                          setNewItemErrors((current) => ({ ...current, service: '' }))
                          setItemsError('')
                        }}
                        placeholder="Pilih layanan"
                        options={(services ?? []).map((service) => ({
                          value: service.id,
                          label: `${service.name} · ${formatRupiah(service.price)}/${service.unit}`,
                        }))}
                      />
                    </Field>
                    <Field label="Jumlah" htmlFor="new-order-quantity" error={newItemErrors.quantity}>
                      <Input
                        id="new-order-quantity"
                        type="number"
                        inputMode="decimal"
                        min="0.01"
                        max="100000"
                        step="0.01"
                        value={newQuantity}
                        onChange={(event) => {
                          setNewQuantity(event.target.value)
                          setNewItemErrors((current) => ({ ...current, quantity: '' }))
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
                      className="w-full sm:mt-[26px] sm:w-auto"
                      onClick={addItem}
                    >
                      Tambah item
                    </Button>
                  </div>
                  <AnimatePresence initial={false}>
                    {selectedNewService ? (
                      <motion.div
                        key={selectedNewService.id}
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -4 }}
                        transition={stateChange}
                        className="mt-3 flex flex-wrap items-start justify-between gap-2 rounded-lg border border-line bg-surface p-3"
                      >
                        <div className="flex min-w-0 flex-1 items-start gap-2.5">
                          <ServiceUnitTile unit={selectedNewService.unit} size="sm" />
                          <div className="min-w-0">
                            <p className="break-words text-sm font-semibold text-ink">
                              {selectedNewService.name}
                            </p>
                            <p className="mt-0.5 line-clamp-2 text-sm text-muted">
                              {selectedNewService.description || 'Belum ada keterangan layanan.'}
                            </p>
                          </div>
                        </div>
                        <ServicePrice
                          price={selectedNewService.price}
                          unit={selectedNewService.unit}
                          size="sm"
                          className="shrink-0"
                        />
                      </motion.div>
                    ) : null}
                  </AnimatePresence>
                </>
              )}
            </div>
          ) : null}
        </div>
      </Card>

      <div className="space-y-4 xl:sticky xl:top-24 xl:self-start">
        <Card className="p-5">
          <SectionTitle>Ringkasan</SectionTitle>
          <dl>
            <KeyValue label="Jumlah layanan" value={form.items.length} />
            <KeyValue label="Total pesanan" value={formatRupiah(total)} strong />
          </dl>
          {!locked ? (
            <>
              <Button
                className="mt-4"
                fullWidth
                icon={Save}
                loading={updateMutation.isPending}
                onClick={save}
              >
                Simpan perubahan
              </Button>
              <p className="mt-2 text-sm text-muted">
                {itemsEditable
                  ? 'Perubahan layanan menghitung ulang total pesanan.'
                  : 'Layanan dan total dikunci karena pembayaran sudah tercatat.'}
              </p>
            </>
          ) : (
            <p className="mt-4 rounded-lg bg-success-container p-3 text-sm text-success-on-container">
              Pesanan selesai. Tidak ada perubahan yang dapat disimpan.
            </p>
          )}
        </Card>

        <Card className="p-5">
          <SectionTitle>Informasi lainnya</SectionTitle>
          <dl>
            <KeyValue label="Diterima" value={formatDateTime(order.receivedAt)} />
            <KeyValue label="Karyawan" value={order.employeeName ?? 'Belum diisi'} />
            <KeyValue label="Terakhir diubah" value={formatDateTime(order.updatedAt)} />
          </dl>
        </Card>
      </div>
    </div>
  )
}

/* -------------------------------------------------------------------------- */
/* Pembayaran                                                                 */
/* -------------------------------------------------------------------------- */

function PaymentTab({ order, refresh, isStaff }) {
  const toast = useToast()
  const [open, setOpen] = useState(false)
  const [form, setForm] = useState({ amount: '', paymentMethod: 'cash', referenceNo: '', notes: '' })
  const [amountError, setAmountError] = useState('')
  const queryClient = useQueryClient()

  const paymentMutation = useMutation({
    mutationFn: (payload) => recordPayment({ data: payload }),
    onSuccess: () => {
      refresh()
      queryClient.invalidateQueries({ queryKey: ['payments'] })
      setOpen(false)
      setForm({ amount: '', paymentMethod: 'cash', referenceNo: '', notes: '' })
      setAmountError('')
      toast.success('Pembayaran tercatat')
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const summary = order.paymentSummary

  const submit = () => {
    if (paymentMutation.isPending) return
    const amount = Number(form.amount)
    if (!Number.isFinite(amount) || amount <= 0) {
      setAmountError('Masukkan nominal pembayaran lebih besar dari nol.')
      return
    }
    if (amount > summary.remaining + 0.000001) {
      setAmountError('Nominal pembayaran tidak boleh melebihi sisa tagihan.')
      return
    }
    setAmountError('')
    paymentMutation.mutate({
      orderId: order.id,
      amount,
      paymentMethod: form.paymentMethod,
      referenceNo: form.referenceNo || null,
      notes: form.notes || null,
    })
  }

  return (
    <Card className="p-5">
      <SectionTitle>Pembayaran</SectionTitle>

      <div className="grid gap-3 sm:grid-cols-3">
        <div className="rounded-lg border border-line bg-canvas p-3">
          <p className="flex items-center gap-2 text-sm text-muted">
            <span
              aria-hidden="true"
              className="grid size-7 shrink-0 place-items-center rounded-md bg-brand-container text-brand-on-container"
            >
              <ReceiptText className="size-4" />
            </span>
            Total tagihan
          </p>
          <p className="mt-1 text-lg font-bold tabular-nums text-ink">{formatRupiah(summary.totalAmount, { precise: true })}</p>
        </div>
        <div className="rounded-lg border border-line bg-canvas p-3">
          <p className="flex items-center gap-2 text-sm text-muted">
            <span
              aria-hidden="true"
              className="grid size-7 shrink-0 place-items-center rounded-md bg-success-container text-success-on-container"
            >
              <CheckCircle2 className="size-4" />
            </span>
            Sudah dibayar
          </p>
          <p className="mt-1 text-lg font-bold tabular-nums text-success-on-container">{formatRupiah(summary.paidAmount, { precise: true })}</p>
        </div>
        <div className="rounded-lg border border-line bg-canvas p-3">
          <p className="flex items-center gap-2 text-sm text-muted">
            <span
              aria-hidden="true"
              className="grid size-7 shrink-0 place-items-center rounded-md bg-warning-container text-warning-on-container"
            >
              <CreditCard className="size-4" />
            </span>
            Sisa tagihan
          </p>
          <p className="mt-1 text-lg font-bold tabular-nums text-warning-on-container">{formatRupiah(summary.remaining, { precise: true })}</p>
        </div>
      </div>

      <div className="mt-5">
        <p className="mb-2 font-bold text-ink">Riwayat pembayaran</p>
        {order.payments.length === 0 ? (
          <p className="rounded-lg border border-line bg-canvas p-4 text-center text-sm text-muted">
            Belum ada pembayaran.
          </p>
        ) : (
          <ul className="divide-y divide-line rounded-lg border border-line">
            {order.payments.map((payment) => (
              <li key={payment.id} className="flex flex-wrap items-start justify-between gap-2 p-3">
                <div className="min-w-0">
                  <p className="font-bold text-ink">{formatRupiah(payment.amount, { precise: true })}</p>
                  <p className="text-sm text-muted">
                    <PaymentMethodLabel method={payment.paymentMethod} /> ·{' '}
                    {formatDateTime(payment.paymentDate)}
                  </p>
                  {payment.notes ? (
                    <p className="mt-1 text-sm text-ink">{payment.notes}</p>
                  ) : null}
                </div>
                {payment.referenceNo ? (
                  <p className="shrink-0 text-xs text-muted">
                    Ref. <span className="break-all font-mono font-semibold text-ink">{payment.referenceNo}</span>
                  </p>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </div>

      {isStaff && summary.remaining > 0 ? (
        <>
          <Button className="mt-5" icon={CreditCard} onClick={() => { setAmountError(''); setOpen(true) }}>
            Catat pembayaran
          </Button>

          <Modal
            open={open}
            onClose={() => {
              if (paymentMutation.isPending) return
              setOpen(false)
              setAmountError('')
            }}
            title="Catat pembayaran"
            footer={
              <>
                <Button
                  variant="secondary"
                  disabled={paymentMutation.isPending}
                  onClick={() => { setOpen(false); setAmountError('') }}
                >
                  Batal
                </Button>
                <Button
                  icon={CheckCircle2}
                  loading={paymentMutation.isPending}
                  onClick={submit}
                >
                  Simpan pembayaran
                </Button>
              </>
            }
          >
            <div className="space-y-4">
              <p className="rounded-lg bg-warning-container p-3 text-sm font-semibold text-warning-on-container">
                Sisa tagihan: {formatRupiah(summary.remaining, { precise: true })}
              </p>
              <Field label="Nominal" htmlFor="payment-amount" required error={amountError}>
                <Input
                  id="payment-amount"
                  type="number"
                  min="0.01"
                  step="0.01"
                  max={summary.remaining}
                  value={form.amount}
                  onChange={(event) => {
                    setForm((current) => ({ ...current, amount: event.target.value }))
                    setAmountError('')
                  }}
                  placeholder="0"
                />
              </Field>
              <Field label="Metode pembayaran" htmlFor="payment-method" required>
                <Select
                  id="payment-method"
                  value={form.paymentMethod}
                  onChange={(event) =>
                    setForm((current) => ({ ...current, paymentMethod: event.target.value }))
                  }
                  options={PAYMENT_METHODS.map((method) => ({
                    value: method,
                    label: PAYMENT_METHOD_LABELS[method],
                  }))}
                />
              </Field>
              <Field label="Nomor referensi" htmlFor="payment-reference" hint="Opsional">
                <Input
                  id="payment-reference"
                  maxLength={100}
                  value={form.referenceNo}
                  onChange={(event) =>
                    setForm((current) => ({ ...current, referenceNo: event.target.value }))
                  }
                  placeholder="Mis. TRX-12345"
                />
              </Field>
              <Field label="Catatan" htmlFor="payment-notes" hint="Opsional">
                <Textarea
                  id="payment-notes"
                  rows={2}
                  maxLength={1000}
                  value={form.notes}
                  onChange={(event) =>
                    setForm((current) => ({ ...current, notes: event.target.value }))
                  }
                />
              </Field>
            </div>
          </Modal>
        </>
      ) : isStaff ? (
        <p className="mt-5 flex items-center gap-2 text-sm font-semibold text-success-on-container">
          <CheckCircle2 aria-hidden="true" className="size-5" />
          Tagihan sudah lunas.
        </p>
      ) : null}
    </Card>
  )
}

export function OrderDetailRoute() {
  const { orderId } = useParams({ from: '/app/orders/$orderId' })
  return <OrderDetail orderId={orderId} />
}
