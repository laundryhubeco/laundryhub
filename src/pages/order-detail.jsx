import { useState } from 'react'

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useNavigate, useParams } from '@tanstack/react-router'
import { AnimatePresence, motion } from 'framer-motion'
import { CheckCircle2, CreditCard, Plus, Save, Trash2, Truck } from 'lucide-react'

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
import { formatRupiah, roundMoney } from '@/lib/money'
import { useToast } from '@/lib/toast-context'
import { errorMessage } from '@/lib/error-message'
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
        <SectionTitle action={<Badge tone="neutral">Eksperimental</Badge>}>
          Risiko keterlambatan (Model 3)
        </SectionTitle>

        {lateRiskQuery.isLoading ? (
          <p className="text-sm text-muted">Menghitung estimasi risiko...</p>
        ) : lateRiskQuery.isError ? (
          <p className="text-sm text-muted">
            Prediksi belum tersedia. {errorMessage(lateRiskQuery.error)}
          </p>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-3">
              <p className="text-3xl font-bold text-ink">
                {lateRiskQuery.data.late_probability_percent.toFixed(2)}%
              </p>
              <Badge tone="neutral">
                Risiko {(
                  {
                    high: 'tinggi',
                    medium: 'sedang',
                    low: 'rendah',
                  }[lateRiskQuery.data.risk_tier] ??
                  lateRiskQuery.data.risk_tier
                )}
              </Badge>
            </div>
            <p className="mt-2 text-sm text-muted">
              Estimasi probabilitas pesanan selesai melewati waktu estimasi.
              Bukan kepastian keterlambatan.
            </p>
          </>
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
                transition={{ duration: 0.2 }}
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
            <li key={item.id} className="flex items-center justify-between gap-3 py-2">
              <div>
                <p className="font-semibold text-ink">{item.serviceName}</p>
                <p className="text-sm text-muted">
                  {item.quantity} {item.unit} × {formatRupiah(item.unitPrice)}
                </p>
              </div>
              <p className="font-bold text-ink">{formatRupiah(item.lineTotal)}</p>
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
  const { data: services } = useQuery({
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
      quantity: item.quantity,
      unitPrice: item.unitPrice,
    })),
  }))
  const [newServiceId, setNewServiceId] = useState('')
  const [newQuantity, setNewQuantity] = useState('')

  const updateMutation = useMutation({
    mutationFn: (payload) => updateOrderDetails({ data: payload }),
    onSuccess: () => {
      refresh()
      queryClient.invalidateQueries({ queryKey: ['customers'] })
      toast.success('Detail pesanan disimpan')
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const locked = order.status === 'completed'
  const paymentsLocked = order.paymentSummary.paidAmount > 0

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

  const addItem = () => {
    const service = services?.find((item) => item.id === newServiceId)
    const quantity = Number(newQuantity)
    if (!service || !Number.isFinite(quantity) || quantity <= 0) {
      toast.error('Pilih layanan dan masukkan jumlah yang benar')
      return
    }
    if (quantity > 100000) {
      toast.error('Jumlah layanan maksimal 100.000')
      return
    }
    setForm((current) => {
      const existingIndex = current.items.findIndex((item) => item.serviceId === service.id)
      if (existingIndex === -1) {
        return {
          ...current,
          items: [
            ...current.items,
            {
              serviceId: service.id,
              serviceName: service.name,
              unit: service.unit,
              quantity: roundMoney(quantity),
              unitPrice: service.price,
            },
          ],
        }
      }
      return {
        ...current,
        items: current.items.map((item, index) =>
          index === existingIndex
            ? { ...item, quantity: roundMoney(item.quantity + quantity) }
            : item,
        ),
      }
    })
    setNewServiceId('')
    setNewQuantity('')
  }

  const changeQuantity = (index, value) => {
    setForm((current) => ({
      ...current,
      items: current.items.map((item, itemIndex) =>
        itemIndex === index ? { ...item, quantity: Number(value) } : item,
      ),
    }))
  }

  const removeItem = (index) => {
    setForm((current) => ({
      ...current,
      items: current.items.filter((_, itemIndex) => itemIndex !== index),
    }))
  }

  const total = roundMoney(
    form.items.reduce(
      (sum, item) => sum + roundMoney(Number(item.quantity || 0) * Number(item.unitPrice || 0)),
      0,
    ),
  )

  const save = () => {
    if (form.items.length === 0) {
      toast.error('Pesanan harus memiliki minimal satu layanan')
      return
    }
    if (form.items.some((item) => !Number.isFinite(item.quantity) || item.quantity <= 0 || item.quantity > 100000)) {
      toast.error('Jumlah setiap layanan harus antara 0,01 dan 100.000')
      return
    }
    const originalItems = order.items.map((item) => ({
      serviceId: item.serviceId,
      quantity: item.quantity,
    }))
    const currentItems = form.items.map((item) => ({
      serviceId: item.serviceId,
      quantity: item.quantity,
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
    <div className="grid gap-6 lg:grid-cols-3">
      <Card className="p-5 lg:col-span-2">
        <SectionTitle>Informasi pesanan</SectionTitle>
        {locked ? (
          <p className="mb-4 rounded-lg bg-success-container p-3 text-sm font-semibold text-success-on-container">
            Pesanan sudah selesai. Detail tidak dapat diubah.
          </p>
        ) : null}
        {paymentsLocked && !locked ? (
          <p className="mb-4 rounded-lg bg-warning-container p-3 text-sm font-semibold text-warning-on-container">
            Pembayaran sudah tercatat. Layanan dan total pesanan tidak dapat diubah agar nominal pembayaran tetap konsisten.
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
          <div className="space-y-3">
            {form.items.map((item, index) => (
              <div key={`${item.serviceId}-${index}`} className="flex flex-col gap-2 sm:flex-row sm:items-center">
                <div className="min-w-0 flex-1">
                  <p className="font-semibold text-ink">{item.serviceName}</p>
                  <p className="text-sm text-muted">
                    {formatRupiah(item.unitPrice)} / {item.unit}
                  </p>
                </div>
                <div className="sm:w-28">
                  <Field label="Jumlah" htmlFor={`order-item-quantity-${item.serviceId}-${index}`}>
                    <Input
                      id={`order-item-quantity-${item.serviceId}-${index}`}
                      type="number"
                      min="0.01"
                      max="100000"
                      step="0.01"
                      value={item.quantity}
                      disabled={locked || paymentsLocked}
                      onChange={(event) => changeQuantity(index, event.target.value)}
                    />
                  </Field>
                </div>
                <p className="w-28 text-right font-bold text-ink">
                  {formatRupiah(roundMoney(item.quantity * item.unitPrice))}
                </p>
              {!locked && !paymentsLocked ? (
                  <Button
                    variant="ghost"
                    icon={Trash2}
                    aria-label={`Hapus ${item.serviceName}`}
                    onClick={() => removeItem(index)}
                  />
                ) : null}
              </div>
            ))}
          </div>

          {!locked && !paymentsLocked ? (
            <div className="mt-4 flex flex-col gap-2 rounded-lg border border-line bg-canvas p-3 sm:flex-row sm:items-end">
              <div className="flex-1">
                <Field label="Layanan baru" htmlFor="new-order-service">
                  <Select
                    id="new-order-service"
                    value={newServiceId}
                    onChange={(event) => setNewServiceId(event.target.value)}
                    placeholder="Pilih layanan"
                    options={(services ?? []).map((service) => ({
                      value: service.id,
                      label: `${service.name} · ${formatRupiah(service.price)}/${service.unit}`,
                    }))}
                  />
                </Field>
              </div>
              <div className="sm:w-28">
                <Field label="Jumlah" htmlFor="new-order-quantity">
                  <Input
                    id="new-order-quantity"
                    type="number"
                    min="0.01"
                    max="100000"
                    step="0.01"
                    value={newQuantity}
                    onChange={(event) => setNewQuantity(event.target.value)}
                    placeholder="0"
                  />
                </Field>
              </div>
              <Button variant="secondary" icon={Plus} onClick={addItem}>
                Tambah
              </Button>
            </div>
          ) : null}
        </div>
      </Card>

      <div className="space-y-4">
        <Card className="p-5">
          <SectionTitle>Ringkasan</SectionTitle>
          <dl>
            <KeyValue label="Jumlah layanan" value={form.items.length} />
            <KeyValue label="Total pesanan" value={formatRupiah(total)} strong />
          </dl>
          {!locked ? (
            <Button
              className="mt-4"
              fullWidth
              icon={Save}
              loading={updateMutation.isPending}
              onClick={save}
            >
              Simpan perubahan
            </Button>
          ) : null}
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
      <SectionTitle
        action={<PaymentBadge status={summary.status} />}
      >
        Pembayaran
      </SectionTitle>

      <div className="grid gap-3 sm:grid-cols-3">
        <div className="rounded-lg bg-canvas p-3">
          <p className="text-sm text-muted">Total tagihan</p>
          <p className="mt-1 text-lg font-bold text-ink">{formatRupiah(summary.totalAmount, { precise: true })}</p>
        </div>
        <div className="rounded-lg bg-canvas p-3">
          <p className="text-sm text-muted">Sudah dibayar</p>
          <p className="mt-1 text-lg font-bold text-success-on-container">{formatRupiah(summary.paidAmount, { precise: true })}</p>
        </div>
        <div className="rounded-lg bg-canvas p-3">
          <p className="text-sm text-muted">Sisa tagihan</p>
          <p className="mt-1 text-lg font-bold text-warning-on-container">{formatRupiah(summary.remaining, { precise: true })}</p>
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
                  <Badge tone="neutral">{payment.referenceNo}</Badge>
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
