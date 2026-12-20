import { useMemo, useState } from 'react'

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Copy, CircleCheck, CircleMinus, Mail, Phone, Plus, Search, ShieldCheck, Trash2, UserRoundPlus } from 'lucide-react'

import { createEmployeeByOwner, deleteEmployeeByOwner, listStaff } from '@/lib/api'
import { formatDate } from '@/lib/format'
import { errorMessage } from '@/lib/error-message'
import { useToast } from '@/lib/toast-context'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorState,
  Field,
  Input,
  LoadingState,
  Modal,
  PageHeader,
} from '@/components/ui'

const EMPTY_FORM = { fullName: '', email: '', phone: '' }
const EMPTY_STAFF = []

export function StaffList() {
  const queryClient = useQueryClient()
  const toast = useToast()
  const [search, setSearch] = useState('')
  const [adding, setAdding] = useState(false)
  const [deleting, setDeleting] = useState(null)
  const [createdEmployee, setCreatedEmployee] = useState(null)
  const [copied, setCopied] = useState(false)
  const [form, setForm] = useState(EMPTY_FORM)
  const [errors, setErrors] = useState({})

  const staffQuery = useQuery({ queryKey: ['staff'], queryFn: () => listStaff() })
  const staff = staffQuery.data ?? EMPTY_STAFF
  const employees = staff.filter((person) => person.role === 'employee')
  const owners = staff.filter((person) => person.role === 'owner')
  const filteredStaff = useMemo(() => {
    const query = search.trim().toLocaleLowerCase('id')
    if (!query) return staff
    return staff.filter((person) =>
      [person.full_name, person.email, person.phone]
        .filter(Boolean)
        .some((value) => value.toLocaleLowerCase('id').includes(query)),
    )
  }, [search, staff])
  const filteredEmployees = filteredStaff.filter((person) => person.role === 'employee')
  const filteredOwners = filteredStaff.filter((person) => person.role === 'owner')

  const openAdd = () => {
    setForm(EMPTY_FORM)
    setErrors({})
    setAdding(true)
  }

  const createMutation = useMutation({
    mutationFn: (payload) => createEmployeeByOwner({ data: payload }),
    onSuccess: (employee) => {
      const staffRecord = Object.fromEntries(
        Object.entries(employee).filter(([key]) => key !== 'temporaryPassword'),
      )
      queryClient.setQueryData(['staff'], (current = []) => [...current, staffRecord])
      queryClient.invalidateQueries({ queryKey: ['staff'] })
      setAdding(false)
      setForm(EMPTY_FORM)
      setErrors({})
      setCreatedEmployee(employee)
      setCopied(false)
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const deleteMutation = useMutation({
    mutationFn: (employee) => deleteEmployeeByOwner({ data: { id: employee.id } }),
    onSuccess: (_removed, employee) => {
      queryClient.invalidateQueries({ queryKey: ['staff'] })
      setDeleting(null)
      toast.success(`Akun karyawan "${employee.full_name}" dihapus.`)
    },
    onError: (error) => toast.error(errorMessage(error)),
  })

  const handleSubmit = (event) => {
    event.preventDefault()
    const nextErrors = {}
    if (form.fullName.trim().length < 2) nextErrors.fullName = 'Masukkan nama lengkap karyawan.'
    if (!/^\S+@\S+\.\S+$/.test(form.email.trim())) nextErrors.email = 'Masukkan alamat email yang valid.'
    if (form.phone.trim().length > 30) nextErrors.phone = 'Nomor telepon maksimal 30 karakter.'
    setErrors(nextErrors)
    if (Object.keys(nextErrors).length > 0) return

    createMutation.mutate({
      fullName: form.fullName.trim(),
      email: form.email.trim().toLowerCase(),
      phone: form.phone.trim(),
    })
  }

  const copyTemporaryPassword = async () => {
    try {
      await navigator.clipboard.writeText(createdEmployee.temporaryPassword)
      setCopied(true)
      toast.success('Kata sandi sementara disalin.')
    } catch {
      toast.error('Gagal menyalin kata sandi. Silakan salin secara manual.')
    }
  }

  return (
    <>
      <PageHeader
        title="Daftar karyawan"
        subtitle="Kelola akun owner dan karyawan yang dapat mengakses operasional LaundryHub."
        action={<Button icon={Plus} onClick={openAdd}>Tambah karyawan</Button>}
      />

      {staffQuery.isLoading ? (
        <LoadingState />
      ) : staffQuery.isError ? (
        <ErrorState message="Gagal memuat karyawan." onRetry={() => staffQuery.refetch()} />
      ) : staff.length === 0 ? (
        <EmptyState
          icon={UserRoundPlus}
          title="Belum ada akun operasional"
          description="Tambahkan akun karyawan untuk mulai mengatur akses operasional."
          action={<Button icon={Plus} onClick={openAdd}>Tambah karyawan</Button>}
        />
      ) : (
        <div className="space-y-6">
          <Card className="flex flex-col gap-4 p-4 sm:flex-row sm:items-center sm:justify-between sm:p-5">
            <div className="flex items-center gap-5">
              <div>
                <p className="text-2xl font-bold tabular-nums text-ink">{staff.length}</p>
                <p className="text-sm text-muted">akun operasional</p>
              </div>
              <div className="h-10 w-px bg-line" aria-hidden="true" />
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-muted">
                <span><strong className="text-ink">{employees.length}</strong> karyawan</span>
                <span><strong className="text-ink">{owners.length}</strong> owner</span>
              </div>
            </div>
            <label className="relative block w-full sm:max-w-sm">
              <span className="sr-only">Cari nama, email, atau telepon</span>
              <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted" />
              <Input
                type="search"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Cari nama, email, atau telepon"
                className="pl-10"
              />
            </label>
          </Card>

          {filteredStaff.length === 0 ? (
            <EmptyState
              icon={Search}
              title="Akun tidak ditemukan"
              description="Coba kata kunci lain atau hapus pencarian."
              action={<Button variant="secondary" onClick={() => setSearch('')}>Hapus pencarian</Button>}
            />
          ) : (
            <div className="space-y-7">
              <StaffSection title="Pemilik" count={filteredOwners.length} people={filteredOwners} />
              <StaffSection
                title="Karyawan"
                count={filteredEmployees.length}
                people={filteredEmployees}
                showEmpty={employees.length === 0 && !search.trim()}
                onDelete={setDeleting}
              />
            </div>
          )}
        </div>
      )}

      <Modal
        open={adding}
        onClose={() => {
          if (!createMutation.isPending) setAdding(false)
        }}
        dismissible={!createMutation.isPending}
        title="Tambah karyawan"
        footer={
          <>
            <Button variant="secondary" disabled={createMutation.isPending} onClick={() => setAdding(false)}>Batal</Button>
            <Button type="submit" form="staff-form" icon={Plus} loading={createMutation.isPending}>Buat akun</Button>
          </>
        }
      >
        <form id="staff-form" onSubmit={handleSubmit} className="space-y-4" noValidate>
          <p className="text-sm leading-6 text-muted">
            Akun dibuat dengan role karyawan. Kata sandi sementara hanya ditampilkan sekali setelah akun berhasil dibuat.
          </p>
          <Field label="Nama lengkap" htmlFor="staff-name" required error={errors.fullName}>
            <Input
              id="staff-name"
              autoComplete="name"
              value={form.fullName}
              onChange={(event) => setForm((current) => ({ ...current, fullName: event.target.value }))}
              placeholder="Nama karyawan"
            />
          </Field>
          <Field label="Email" htmlFor="staff-email" required error={errors.email}>
            <Input
              id="staff-email"
              type="email"
              autoComplete="email"
              value={form.email}
              onChange={(event) => setForm((current) => ({ ...current, email: event.target.value }))}
              placeholder="nama@contoh.id"
            />
          </Field>
          <Field label="Nomor telepon" htmlFor="staff-phone" hint="Opsional" error={errors.phone}>
            <Input
              id="staff-phone"
              type="tel"
              autoComplete="tel"
              value={form.phone}
              onChange={(event) => setForm((current) => ({ ...current, phone: event.target.value }))}
              placeholder="08xxxxxxxxxx"
            />
          </Field>
        </form>
      </Modal>

      <Modal
        open={Boolean(deleting)}
        onClose={() => {
          if (!deleteMutation.isPending) setDeleting(null)
        }}
        dismissible={!deleteMutation.isPending}
        title="Hapus akun karyawan"
        footer={
          <>
            <Button
              variant="secondary"
              disabled={deleteMutation.isPending}
              onClick={() => setDeleting(null)}
            >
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
              Hapus akun
            </Button>
          </>
        }
      >
        {deleting ? (
          <div className="space-y-3 text-sm leading-6 text-muted">
            <p>
              Akun karyawan <span className="font-semibold text-ink">{deleting.full_name}</span>
              {deleting.email ? ` (${deleting.email})` : ''} akan dihapus permanen dan tidak dapat masuk lagi ke LaundryHub.
            </p>
            <p className="rounded-lg border border-line bg-canvas p-3">
              Akun yang sudah tercatat pada riwayat pesanan atau pembayaran tidak dapat dihapus.
            </p>
          </div>
        ) : null}
      </Modal>

      <Modal
        open={Boolean(createdEmployee)}
        onClose={() => setCreatedEmployee(null)}
        dismissible={false}
        title="Akun karyawan dibuat"
        footer={<Button onClick={() => setCreatedEmployee(null)}>Selesai</Button>}
      >
        {createdEmployee ? (
          <div className="space-y-4">
            <div className="flex items-start gap-3 rounded-lg border border-success/20 bg-success-container p-3 text-success-on-container">
              <ShieldCheck aria-hidden="true" className="mt-0.5 size-5 shrink-0" />
              <p className="text-sm leading-5">Sampaikan kredensial ini kepada karyawan. Kata sandi tidak akan ditampilkan lagi setelah dialog ditutup.</p>
            </div>
            <Credential label="Email" value={createdEmployee.email} />
            <div>
              <p className="mb-1.5 text-sm font-semibold text-ink">Kata sandi sementara</p>
              <div className="flex gap-2">
                <Input readOnly value={createdEmployee.temporaryPassword} aria-label="Kata sandi sementara" className="font-mono text-sm" />
                <Button variant="secondary" icon={copied ? Check : Copy} onClick={copyTemporaryPassword}>
                  {copied ? 'Tersalin' : 'Salin'}
                </Button>
              </div>
            </div>
          </div>
        ) : null}
      </Modal>
    </>
  )
}

function StaffSection({ title, count, people, showEmpty = false, onDelete }) {
  if (count === 0 && !showEmpty) return null

  return (
    <section aria-labelledby={`staff-${title}`}>
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <h2 id={`staff-${title}`} className="text-lg font-bold text-ink">{title}</h2>
          <span className="text-sm font-medium text-muted">{count} akun</span>
        </div>
        {title === 'Karyawan' ? <span className="text-sm text-muted">Akses operasional LaundryHub</span> : null}
      </div>

      {count === 0 ? (
        <Card className="flex flex-col items-start gap-3 p-5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="font-semibold text-ink">Belum ada karyawan</p>
            <p className="mt-1 text-sm text-muted">Tambahkan karyawan agar mereka dapat mencatat dan memproses pesanan.</p>
          </div>
          <span className="text-sm text-muted">Gunakan tombol “Tambah karyawan” di atas.</span>
        </Card>
      ) : (
        <>
          <div className="hidden overflow-hidden rounded-xl border border-line bg-surface md:block">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[920px] text-left">
                <thead className="border-b border-line bg-canvas">
                  <tr>
                    <TableHeader>Nama lengkap</TableHeader>
                    <TableHeader>Email</TableHeader>
                    <TableHeader>Nomor telepon</TableHeader>
                    <TableHeader>Peran</TableHeader>
                    <TableHeader>Status akun</TableHeader>
                    <TableHeader>Bergabung</TableHeader>
                    {onDelete ? <TableHeader className="text-right">Aksi</TableHeader> : null}
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {people.map((person) => (
                    <tr key={person.id} className="transition-colors hover:bg-canvas/70">
                      <td className="px-4 py-3.5">
                        <div className="flex items-center gap-3">
                          <Avatar name={person.full_name} />
                          <span className="font-semibold text-ink">{person.full_name}</span>
                        </div>
                      </td>
                      <td className="px-4 py-3.5 text-sm text-ink">{person.email || 'Email tidak tersedia'}</td>
                      <td className="px-4 py-3.5 text-sm tabular-nums text-muted">{person.phone || '—'}</td>
                      <td className="px-4 py-3.5"><span className="text-sm text-ink">{person.role === 'owner' ? 'Owner' : 'Karyawan'}</span></td>
                      <td className="px-4 py-3.5">
                        <Badge
                          size="compact"
                          tone={person.isActive ? 'success' : 'neutral'}
                          icon={person.isActive ? CircleCheck : CircleMinus}
                        >
                          {person.isActive ? 'Aktif' : 'Nonaktif'}
                        </Badge>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-sm text-muted">{formatDate(person.created_at)}</td>
                      {onDelete ? (
                        <td className="px-4 py-3.5 text-right">
                          <Button
                            variant="dangerGhost"
                            icon={Trash2}
                            aria-label={`Hapus ${person.full_name}`}
                            onClick={() => onDelete(person)}
                          >
                            Hapus
                          </Button>
                        </td>
                      ) : null}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <ul
            aria-label={`Daftar ${title.toLocaleLowerCase('id')}`}
            className="grid gap-3 sm:grid-cols-2 md:hidden"
          >
            {people.map((person) => (
              <li key={person.id} className="h-full">
                <Card className="h-full p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <Avatar name={person.full_name} />
                      <div className="min-w-0">
                        <h3 className="truncate font-bold text-ink">{person.full_name}</h3>
                        <p className="truncate text-sm text-muted">{person.email || 'Email tidak tersedia'}</p>
                      </div>
                    </div>
                    <Badge
                      size="compact"
                      tone={person.isActive ? 'success' : 'neutral'}
                      icon={person.isActive ? CircleCheck : CircleMinus}
                    >
                      {person.isActive ? 'Aktif' : 'Nonaktif'}
                    </Badge>
                  </div>
                  <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-3 text-sm text-muted">
                    <div className="flex flex-wrap gap-x-4 gap-y-2">
                      {person.phone ? <span className="inline-flex items-center gap-1.5"><Phone aria-hidden="true" className="size-4" />{person.phone}</span> : null}
                      <span>Bergabung {formatDate(person.created_at)}</span>
                    </div>
                    {onDelete ? (
                      <Button
                        variant="dangerGhost"
                        icon={Trash2}
                        aria-label={`Hapus ${person.full_name}`}
                        onClick={() => onDelete(person)}
                      >
                        Hapus
                      </Button>
                    ) : null}
                  </div>
                </Card>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}

function TableHeader({ children }) {
  return <th scope="col" className="whitespace-nowrap px-4 py-3 text-xs font-semibold text-muted">{children}</th>
}

function Avatar({ name }) {
  const initials = (name ?? '')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join('') || '?'
  return <span aria-hidden="true" className="grid size-10 shrink-0 place-items-center rounded-lg border border-brand/15 bg-brand-container text-sm font-bold text-brand-on-container">{initials}</span>
}

function Credential({ label, value }) {
  return (
    <div>
      <p className="mb-1.5 text-sm font-semibold text-ink">{label}</p>
      <div className="flex min-h-12 items-center gap-2 rounded-lg border border-control bg-canvas px-3 text-sm text-ink">
        <Mail aria-hidden="true" className="size-4 shrink-0 text-muted" />
        <span className="min-w-0 break-all">{value}</span>
      </div>
    </div>
  )
}
