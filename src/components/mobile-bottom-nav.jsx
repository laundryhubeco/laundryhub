import { Link } from '@tanstack/react-router'

import { isNavItemActive } from '@/lib/sidebar-active'

/**
 * Bottom navigation mobile/tablet yang mengapung dengan lingkaran aktif dan
 * notch pada bar (lihat DESIGN.md §4).
 *
 * - Lingkaran aktif dan notch memakai persentase tab yang sama sehingga tetap
 *   sejajar di semua lebar layar.
 * - Notch adalah mask radial pada `.mobile-nav-bar`; posisinya dianimasikan
 *   lewat properti terdaftar `--nav-x`.
 * - Ikon berasal dari item lucide-react yang sama dengan sidebar desktop.
 */
export function MobileBottomNav({ items, pathname }) {
  const activeIndex = items.findIndex((item) => isNavItemActive(pathname, item))
  const hasActive = activeIndex >= 0
  const safeIndex = hasActive ? activeIndex : 0
  const ActiveIcon = items[safeIndex].icon
  const count = items.length
  const activeCenter = hasActive ? `${((safeIndex + 0.5) / count) * 100}%` : '-50%'

  return (
    <div
      data-mobile-bottom-nav
      className="pointer-events-none fixed inset-x-0 bottom-0 z-30 px-3 pb-[var(--mobile-nav-offset)] pt-8 lg:hidden"
    >
      <nav aria-label="Navigasi utama" className="pointer-events-auto relative mx-auto w-full max-w-[30rem]">
        <div className="relative h-16">
          <div
            aria-hidden="true"
            className="mobile-nav-shadow pointer-events-none absolute inset-0 rounded-[28px]"
          >
            <div
              className="mobile-nav-bar absolute inset-0 rounded-[28px] border border-line bg-surface"
              style={{ '--nav-x': activeCenter }}
            />
          </div>

          {hasActive ? (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 left-0 z-30 flex items-start justify-center transition-transform duration-[320ms] ease-[cubic-bezier(0.65,0,0.35,1)] motion-reduce:transition-none"
              style={{
                width: `${100 / count}%`,
                transform: `translateX(${safeIndex * 100}%)`,
              }}
            >
              <span className="grid size-[52px] -translate-y-5 place-items-center rounded-full border border-brand/20 bg-surface text-brand shadow-[var(--shadow-nav)]">
                <ActiveIcon aria-hidden="true" className="size-[22px]" strokeWidth={2.25} />
              </span>
            </div>
          ) : null}

          <div
            className="relative z-20 grid h-full"
            style={{ gridTemplateColumns: `repeat(${count}, minmax(0, 1fr))` }}
          >
            {items.map((item) => {
              const active = isNavItemActive(pathname, item)
              const Icon = item.icon

              return (
                <Link
                  key={item.to}
                  to={item.to}
                  activeOptions={{ exact: true }}
                  aria-current={active ? 'page' : undefined}
                  data-nav-scope="mobile"
                  className="group relative flex h-16 min-w-0 flex-col items-center justify-end gap-1 rounded-2xl px-0.5 pb-2 pt-2 text-center transition-colors duration-150 ease-out focus-visible:bg-brand-container/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand active:bg-canvas/70"
                >
                  <span
                    aria-hidden="true"
                    className={`grid size-6 place-items-center transition-[color,opacity] duration-150 ease-out ${
                      active ? 'opacity-0' : 'text-muted group-hover:text-ink'
                    }`}
                  >
                    <Icon className="size-5" strokeWidth={2} />
                  </span>
                  <span
                    className={`block max-w-full truncate text-[10px] leading-4 transition-colors duration-150 ease-out min-[380px]:text-[11px] ${
                      active ? 'font-bold text-ink' : 'font-semibold text-muted group-hover:text-ink'
                    }`}
                  >
                    {item.shortLabel ?? item.label}
                  </span>
                </Link>
              )
            })}
          </div>
        </div>
      </nav>
    </div>
  )
}
