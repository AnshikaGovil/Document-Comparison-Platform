import clsx from 'clsx'
import type { ChangeType, RiskLevel, VerificationStatus } from '../api/types'
import { IconAlert, IconCheck, IconClose, IconInfo, IconLock } from './icons'

/**
 * WCAG 2.1 AA (plan.md FE-4.6): change highlighting must not rely on colour
 * alone. Every badge below pairs its colour with a glyph and a text label, so
 * the three channels are redundant rather than the colour being load-bearing.
 *
 * Badges are drawn as a tinted field with a matching text colour and no border.
 * The bordered version they replace put a hard 1px rule around every chip, and a
 * report with forty of them read as a page of boxes — the outline competed with
 * the panel edges that carry the actual structure. A tint says "this is a label"
 * without adding a line the layout has to accommodate.
 */

const CHANGE_META: Record<ChangeType, { glyph: string; label: string; cls: string }> = {
  insert: { glyph: '+', label: 'Inserted', cls: 'bg-ins-soft text-ins' },
  delete: { glyph: '−', label: 'Deleted', cls: 'bg-del-soft text-del' },
  replace: { glyph: '±', label: 'Replaced', cls: 'bg-rep-soft text-rep' },
  move: { glyph: '⇄', label: 'Moved', cls: 'bg-mov-soft text-mov' },
  move_with_edit: { glyph: '⇄±', label: 'Moved + edited', cls: 'bg-mov-soft text-mov' },
  move_uncertain: { glyph: '⇄?', label: 'Move (uncertain)', cls: 'bg-low-soft text-ink-2' },
  format_only: { glyph: '¶', label: 'Format only', cls: 'bg-low-soft text-ink-2' },
  table_change: { glyph: '▦', label: 'Table', cls: 'bg-mov-soft text-mov' },
  image_change: { glyph: '▣', label: 'Image', cls: 'bg-mov-soft text-mov' },
  structure_change: { glyph: '⌸', label: 'Structure', cls: 'bg-accent-soft text-accent' },
  code_semantic: { glyph: '{}', label: 'Code', cls: 'bg-accent-soft text-accent' },
  code_format_only: { glyph: '{ }', label: 'Code format', cls: 'bg-low-soft text-ink-2' },
  metadata_change: { glyph: 'ⓘ', label: 'Metadata', cls: 'bg-low-soft text-ink-2' },
}

const BADGE_BASE =
  'inline-flex items-center gap-1.5 rounded-sharp px-1.5 py-0.5 text-[11px] font-medium leading-4 whitespace-nowrap'

export function ChangeBadge({ type }: { type: ChangeType }) {
  const m = CHANGE_META[type] ?? CHANGE_META.replace
  return (
    <span className={clsx(BADGE_BASE, m.cls)}>
      <span aria-hidden="true" className="font-mono text-[10px] opacity-80">
        {m.glyph}
      </span>
      <span>{m.label}</span>
    </span>
  )
}

const RISK_META: Record<RiskLevel, { glyph: string; cls: string }> = {
  high: { glyph: '▲', cls: 'bg-high-soft text-high' },
  medium: { glyph: '◆', cls: 'bg-med-soft text-med' },
  low: { glyph: '●', cls: 'bg-low-soft text-ink-2' },
}

export function RiskBadge({ level, floored }: { level: RiskLevel; floored?: boolean }) {
  const m = RISK_META[level] ?? RISK_META.low
  return (
    <span
      className={clsx(BADGE_BASE, 'uppercase tracking-wide', m.cls)}
      title={
        floored
          ? 'Risk set by a deterministic rule floor; the analysis cannot lower it'
          : undefined
      }
    >
      <span aria-hidden="true" className="text-[9px]">
        {m.glyph}
      </span>
      {level}
      {floored && (
        <IconLock size={11} className="opacity-70" aria-label="rule-enforced floor" />
      )}
    </span>
  )
}

/**
 * plan.md §7.2 V4: "Verification status is a first-class visual element, not a
 * footnote. An entry that failed entailment must look different from one that
 * passed."
 */
export function VerificationBadge({ status }: { status: VerificationStatus }) {
  const meta = {
    verified: { glyph: '✓', label: 'Verified', cls: 'bg-ins-soft text-ins' },
    grounded: { glyph: '◑', label: 'Quotes grounded', cls: 'bg-accent-soft text-accent' },
    unverified: { glyph: '○', label: 'Unverified', cls: 'bg-low-soft text-ink-2' },
    failed: {
      glyph: '✕',
      label: 'Failed verification',
      cls: 'bg-high-soft text-high font-semibold',
    },
  }[status] ?? { glyph: '○', label: status, cls: 'bg-low-soft text-ink-2' }

  return (
    <span className={clsx(BADGE_BASE, meta.cls)}>
      <span aria-hidden="true" className="text-[10px]">
        {meta.glyph}
      </span>
      {meta.label}
    </span>
  )
}

/* ------------------------------------------------------------------ */

/**
 * The one button.
 *
 * Three variants and two sizes, because a toolbar with four differently-shaped
 * buttons is the single most reliable tell of an interface assembled rather than
 * designed. Every clickable control in this app routes through here or through
 * `Segmented` below.
 */
export function Button({
  variant = 'default',
  size = 'md',
  className,
  ...rest
}: {
  variant?: 'default' | 'primary' | 'ghost'
  size?: 'sm' | 'md'
} & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button className={buttonClass(variant, size, className)} {...rest} />
}

function buttonClass(
  variant: 'default' | 'primary' | 'ghost' = 'default',
  size: 'sm' | 'md' = 'md',
  className?: string,
): string {
  return clsx(
    'inline-flex select-none items-center justify-center gap-1.5 rounded-sharp font-medium',
    'transition-colors duration-100 disabled:pointer-events-none disabled:opacity-40',
    size === 'sm' ? 'h-6 px-2 text-[11px]' : 'h-7 px-2.5 text-xs',
    variant === 'primary' &&
      'bg-accent text-on-accent hover:bg-accent-hover shadow-panel',
    variant === 'default' &&
      'border border-line-strong bg-surface text-ink hover:bg-surface-2',
    variant === 'ghost' && 'text-ink-2 hover:bg-surface-2 hover:text-ink',
    className,
  )
}

/** A square button that holds one icon. Same metrics as `Button`, no padding. */
export function IconButton({
  label,
  size = 'md',
  variant = 'default',
  className,
  children,
  ...rest
}: {
  label: string
  size?: 'sm' | 'md'
  variant?: 'default' | 'primary' | 'ghost'
} & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      title={label}
      aria-label={label}
      className={buttonClass(
        variant,
        size,
        clsx('px-0', size === 'sm' ? 'w-6' : 'w-7', className),
      )}
      {...rest}
    >
      {children}
    </button>
  )
}

/**
 * A segmented control — mutually exclusive options in one recessed track.
 *
 * Used wherever the app previously drew a row of loose bordered buttons whose
 * selected state was a slightly darker border. That state was nearly invisible
 * at 12px; a raised chip inside a sunken track is legible at a glance and says
 * "one of these" rather than "several things you may press".
 */
export function Segmented<T extends string>({
  options,
  value,
  onChange,
  size = 'md',
  className,
}: {
  options: ReadonlyArray<{ value: T; label: React.ReactNode; title?: string; disabled?: boolean }>
  value: T
  onChange: (v: T) => void
  size?: 'sm' | 'md'
  className?: string
}) {
  return (
    <div
      className={clsx(
        'inline-flex items-center gap-0.5 rounded-sharp border border-line bg-surface-2 p-0.5',
        className,
      )}
      role="group"
    >
      {options.map((o) => {
        const active = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            disabled={o.disabled}
            title={o.title}
            aria-pressed={active}
            onClick={() => onChange(o.value)}
            className={clsx(
              'rounded-[2px] font-medium transition-colors duration-100',
              'disabled:pointer-events-none disabled:opacity-40',
              size === 'sm' ? 'h-5 px-1.5 text-[11px]' : 'h-6 px-2 text-xs',
              active
                ? 'bg-surface text-ink shadow-panel'
                : 'text-muted hover:text-ink',
            )}
          >
            {o.label}
          </button>
        )
      })}
    </div>
  )
}

/** A checkbox that is legible at 12px and lines up with the buttons beside it. */
export function Check({
  checked,
  onChange,
  children,
  title,
}: {
  checked: boolean
  onChange: (v: boolean) => void
  children: React.ReactNode
  title?: string
}) {
  return (
    <label
      title={title}
      className="inline-flex cursor-pointer select-none items-center gap-1.5 text-xs text-ink-2 hover:text-ink"
    >
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="h-3.5 w-3.5 accent-[var(--c-accent)]"
      />
      {children}
    </label>
  )
}

export function Spinner({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-2.5 text-sm text-muted" role="status">
      <span className="relative inline-flex h-4 w-4">
        <span className="absolute inset-0 rounded-full border-2 border-line" />
        <span className="absolute inset-0 animate-spin rounded-full border-2 border-transparent border-t-accent" />
      </span>
      {label}
    </div>
  )
}

const CALLOUT_TONE = {
  info: { cls: 'border-line bg-surface-2', icon: 'text-ink-2', Icon: IconInfo },
  warn: { cls: 'border-med/40 bg-med-soft', icon: 'text-med', Icon: IconAlert },
  error: { cls: 'border-high/40 bg-high-soft', icon: 'text-high', Icon: IconClose },
  ok: { cls: 'border-ins/40 bg-ins-soft', icon: 'text-ins', Icon: IconCheck },
} as const

export function Callout({
  tone = 'info',
  title,
  children,
}: {
  tone?: keyof typeof CALLOUT_TONE
  title: string
  children?: React.ReactNode
}) {
  const t = CALLOUT_TONE[tone]
  return (
    <div
      className={clsx('flex gap-2.5 rounded-sharp border p-3 text-sm', t.cls)}
      role="note"
    >
      <t.Icon size={16} className={clsx('mt-px shrink-0', t.icon)} />
      <div className="min-w-0">
        <div className="font-semibold">{title}</div>
        {children && <div className="mt-1 text-ink-2">{children}</div>}
      </div>
    </div>
  )
}
