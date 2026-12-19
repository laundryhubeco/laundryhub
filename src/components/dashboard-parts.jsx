import { Card } from '@/components/ui'

export function SectionHeading({ title, detail }) {
  return (
    <header className="mb-5 flex items-start justify-between gap-3 border-b border-line pb-3">
      <h2 className="text-base font-bold text-ink sm:text-lg">{title}</h2>
      <span className="shrink-0 text-xs text-muted sm:text-sm">{detail}</span>
    </header>
  )
}

export function ChartEmpty({ message }) {
  return <p className="flex min-h-40 items-center justify-center text-center text-sm text-muted">{message}</p>
}

export function ChartSkeleton() {
  return (
    <Card className="min-w-0 p-5 sm:p-6" aria-hidden="true">
      <div className="mb-5 flex items-start justify-between gap-3 border-b border-line pb-3">
        <span className="h-6 w-2/5 max-w-40 rounded bg-surface-subtle" />
        <span className="h-5 w-1/4 max-w-32 rounded bg-surface-subtle" />
      </div>
      <div className="h-64 rounded-lg bg-surface-subtle/60" />
    </Card>
  )
}
