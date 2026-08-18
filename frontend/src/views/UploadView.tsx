import { useRef, useState } from 'react'
import clsx from 'clsx'
import { Callout } from '../components/primitives'
import {
  IconArrowRight,
  IconCheck,
  IconClose,
  IconDocuments,
  IconUpload,
} from '../components/icons'

/**
 * The landing screen: choose two documents, choose how to weigh them, compare.
 *
 * Laid out as a single column on a narrow measure rather than edge to edge. The
 * task is a three-step form, and a form that spans a 2560px monitor makes the
 * user's eye travel for no reason — the constraint is what makes it read as one
 * considered flow instead of three unrelated widgets.
 */

const PROFILES = [
  { key: 'balanced', title: 'Balanced', desc: 'General documents' },
  { key: 'legal', title: 'Legal', desc: 'Contracts — meaning dominates' },
  { key: 'technical', title: 'Technical', desc: 'Specifications — structure matters' },
  { key: 'code', title: 'Code', desc: 'AST structure dominates' },
  { key: 'visual', title: 'Visual', desc: 'Brochures, formatted collateral' },
]

const ACCEPT = '.pdf,.docx,.txt,.md,.markdown,.py,.js,.ts,.java,.cs'

export default function UploadView({
  onSubmit,
  busy,
  error,
}: {
  onSubmit: (a: File, b: File, profile: string) => void
  busy: boolean
  error: string | null
}) {
  const [fileA, setFileA] = useState<File | null>(null)
  const [fileB, setFileB] = useState<File | null>(null)
  const [profile, setProfile] = useState('balanced')

  const ready = !!fileA && !!fileB && !busy

  return (
    <div className="mx-auto flex min-h-screen w-full max-w-2xl flex-col justify-center px-6 py-12">
      <header className="flex items-start gap-3">
        <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-sharp border border-line bg-surface text-accent shadow-panel">
          <IconDocuments size={18} />
        </span>
        <div>
          <h1 className="text-[22px] font-semibold leading-tight tracking-[-0.01em]">
            Compare two documents
          </h1>
          <p className="mt-1 text-sm text-ink-2">
            PDF, Word, plain text, Markdown or source code. The format is
            detected from the file's content, not from its extension.
          </p>
        </div>
      </header>

      {error && (
        <div className="mt-6">
          <Callout tone="error" title="Comparison failed">
            {error}
          </Callout>
        </div>
      )}

      <div className="mt-8">
        <Step n={1} label="Choose the documents" />
        <div className="mt-3 grid items-stretch gap-3 sm:grid-cols-[1fr_auto_1fr]">
          <Drop
            label="Original"
            hint="The earlier version"
            file={fileA}
            onFile={setFileA}
            onClear={() => setFileA(null)}
          />
          <div className="hidden items-center justify-center sm:flex">
            <IconArrowRight size={18} className="text-muted" />
          </div>
          <Drop
            label="Revised"
            hint="The version to check"
            file={fileB}
            onFile={setFileB}
            onClear={() => setFileB(null)}
          />
        </div>
      </div>

      <fieldset className="mt-8">
        <Step n={2} label="Choose how to weigh the difference" as="legend" />
        <p className="mt-1 text-xs text-muted">
          The profile sets how much text, structure, meaning and formatting each
          count toward the similarity score.
        </p>
        {/* One column, not a grid. Five options in a two-column grid leave an
            orphan in the last cell, and the eye reads that hole as a missing
            sixth option. A list also puts every title on the same left edge,
            which is what makes five similar labels scannable. */}
        <div className="mt-3 divide-y divide-line-soft overflow-hidden rounded-sharp border border-line bg-surface">
          {PROFILES.map((p) => {
            const active = profile === p.key
            return (
              <label
                key={p.key}
                className={clsx(
                  'flex cursor-pointer items-center gap-2.5 px-3 py-2.5 transition-colors duration-100',
                  active ? 'bg-accent-soft' : 'hover:bg-surface-2',
                )}
              >
                <input
                  type="radio"
                  name="profile"
                  value={p.key}
                  checked={active}
                  onChange={() => setProfile(p.key)}
                  className="sr-only"
                />
                <span
                  className={clsx(
                    'flex h-4 w-4 shrink-0 items-center justify-center rounded-full border transition-colors duration-100',
                    active
                      ? 'border-accent bg-accent text-on-accent'
                      : 'border-line-strong',
                  )}
                  aria-hidden="true"
                >
                  {active && <IconCheck size={10} strokeWidth={2.8} />}
                </span>
                <span
                  className={clsx(
                    'w-20 shrink-0 text-[13px] font-medium',
                    active ? 'text-accent' : 'text-ink',
                  )}
                >
                  {p.title}
                </span>
                <span className="min-w-0 flex-1 truncate text-xs text-muted">
                  {p.desc}
                </span>
              </label>
            )
          })}
        </div>
      </fieldset>

      <div className="mt-8 flex items-center gap-3">
        <button
          disabled={!ready}
          onClick={() => fileA && fileB && onSubmit(fileA, fileB, profile)}
          className={clsx(
            'inline-flex h-9 select-none items-center gap-2 rounded-sharp px-4 text-sm font-medium',
            'transition-colors duration-100',
            // A faded accent reads as "enabled but dim". A disabled control
            // should look like a different thing, not a weaker version of the
            // same one.
            ready || busy
              ? 'bg-accent text-on-accent shadow-panel hover:bg-accent-hover'
              : 'cursor-not-allowed bg-surface-3 text-muted',
          )}
        >
          {busy ? (
            <>
              <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />
              Comparing…
            </>
          ) : (
            <>
              Compare documents
              <IconArrowRight size={15} />
            </>
          )}
        </button>
        {!ready && !busy && (
          <span className="text-xs text-muted">
            {!fileA && !fileB
              ? 'Choose both documents to continue'
              : 'One more document to choose'}
          </span>
        )}
      </div>
    </div>
  )
}

function Step({
  n,
  label,
  as: Tag = 'h2',
}: {
  n: number
  label: string
  as?: 'h2' | 'legend'
}) {
  return (
    <Tag className="flex items-center gap-2 p-0 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
      <span className="flex h-4 w-4 items-center justify-center rounded-full bg-surface-3 text-[10px] font-semibold text-ink-2">
        {n}
      </span>
      {label}
    </Tag>
  )
}

function Drop({
  label,
  hint,
  file,
  onFile,
  onClear,
}: {
  label: string
  hint: string
  file: File | null
  onFile: (f: File) => void
  onClear: () => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        const f = e.dataTransfer.files?.[0]
        if (f) onFile(f)
      }}
      className={clsx(
        'relative flex min-h-[7.5rem] flex-col rounded-sharp border p-3 transition-colors duration-100',
        over
          ? 'border-accent bg-accent-soft'
          : file
            ? 'border-line bg-surface'
            : 'border-dashed border-line-strong bg-surface-2/60',
      )}
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
          {label}
        </span>
        {file && (
          <button
            onClick={onClear}
            title="Remove this file"
            aria-label={`Remove ${file.name}`}
            className="-mr-1 -mt-1 rounded-sharp p-1 text-muted transition-colors duration-100 hover:bg-surface-2 hover:text-ink"
          >
            <IconClose size={13} />
          </button>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT}
        className="sr-only"
        aria-label={`${label} document`}
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onFile(f)
        }}
      />

      {file ? (
        <div className="mt-2 flex min-w-0 flex-1 flex-col justify-between gap-2">
          <div className="flex min-w-0 items-start gap-2">
            <IconDocuments size={16} className="mt-px shrink-0 text-accent" />
            <div className="min-w-0">
              <div className="truncate text-[13px] font-medium" title={file.name}>
                {file.name}
              </div>
              <div className="text-xs tabular-nums text-muted">
                {formatSize(file.size)}
              </div>
            </div>
          </div>
          <button
            onClick={() => inputRef.current?.click()}
            className="self-start text-[11px] font-medium text-accent hover:underline"
          >
            Choose a different file
          </button>
        </div>
      ) : (
        <div className="mt-2 flex flex-1 flex-col items-center justify-center gap-1.5 text-center">
          <IconUpload size={18} className="text-muted" />
          <button
            onClick={() => inputRef.current?.click()}
            className="text-[13px] font-medium text-accent hover:underline"
          >
            Choose a file
          </button>
          <span className="text-xs text-muted">or drop it here — {hint}</span>
        </div>
      )}
    </div>
  )
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
