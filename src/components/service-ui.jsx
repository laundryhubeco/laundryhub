import { CircleCheck, CircleMinus, Layers, Scale, Shirt } from 'lucide-react'

import { formatRupiah } from '@/lib/money'
import { Badge } from '@/components/ui'

const PRICE_SIZES = {
  sm: 'text-sm',
  md: 'text-base',
  lg: 'text-xl',
  xl: 'text-2xl',
}

const UNIT_SIZES = {
  sm: 'text-xs',
  md: 'text-sm',
  lg: 'text-sm',
  xl: 'text-base',
}

const UNIT_ICONS = {
  kg: Scale,
  pcs: Shirt,
  pasang: Layers,
}

// Aksen warna per satuan memakai token status yang sudah ada di DESIGN.md.
// Warna hanya muncul sebagai penanda kecil pada ikon dan filter, bukan latar kartu.
const UNIT_TONES = {
  kg: 'border-brand/15 bg-brand-container text-brand-on-container',
  pcs: 'border-status-washing/15 bg-status-washing-container text-status-washing-on-container',
  pasang: 'border-status-ironing/15 bg-status-ironing-container text-status-ironing-on-container',
}

const UNIT_TILE_SIZES = {
  sm: { box: 'size-8 rounded-lg', icon: 'size-4' },
  md: { box: 'size-10 rounded-lg', icon: 'size-5' },
  lg: { box: 'size-12 rounded-xl', icon: 'size-6' },
}

export function ServicePrice({ price, unit, size = 'md', className = '' }) {
  return (
    <span className={`inline-flex flex-wrap items-baseline gap-x-1 ${className}`}>
      <span className={`font-bold tracking-tight tabular-nums text-ink ${PRICE_SIZES[size] ?? PRICE_SIZES.md}`}>
        {formatRupiah(price)}
      </span>
      <span className={`font-medium text-muted ${UNIT_SIZES[size] ?? UNIT_SIZES.md}`}>
        /{unit}
      </span>
    </span>
  )
}

export function ServiceUnitIcon({ unit, className = 'size-5' }) {
  const Icon = UNIT_ICONS[unit] ?? Shirt
  return <Icon aria-hidden="true" className={className} />
}

export function ServiceUnitTile({ unit, size = 'md', className = '' }) {
  const tile = UNIT_TILE_SIZES[size] ?? UNIT_TILE_SIZES.md
  return (
    <span
      aria-hidden="true"
      className={`grid shrink-0 place-items-center border ${UNIT_TONES[unit] ?? UNIT_TONES.kg} ${tile.box} ${className}`}
    >
      <ServiceUnitIcon unit={unit} className={tile.icon} />
    </span>
  )
}

export function ServiceStatusBadge({ active }) {
  return (
    <Badge size="compact" tone={active ? 'success' : 'neutral'} icon={active ? CircleCheck : CircleMinus}>
      {active ? 'Aktif' : 'Nonaktif'}
    </Badge>
  )
}
