# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state of this repository

A working document-comparison platform: a FastAPI backend (`backend/app/`) and a React + Vite
frontend (`frontend/src/`), plus the evaluation corpus described below. There is still **no VCS**
(`git status` will fail; it is not a repository) and no packaging, container, or CI tooling — those
are deliberately out of scope, and `execution_steps.md` §8.2 records what that displaced.

Read `execution_steps.md` before running anything. It is the operational record: how to start the
system, what was actually measured, every deviation forced by the hardware, and every defect found
by running against the corpus. `plan.md` and `design_document.md` are the intent; `execution_steps.md`
is what happened.

### Commands

Backend (from `backend/`, with `.venv` activated):

```bash
python -m pytest tests -q                 # full suite — 435 tests
python -m pytest tests -q -m "not slow"   # skip the C14 TED latency gate
python -m pytest tests -q -m "not corpus" # skip anything needing real_world_corpus/
uvicorn app.api:app --host 127.0.0.1 --port 8000
python scripts/verify_end_to_end.py       # the graded-pair pipeline check
```

Frontend (from `frontend/`):

```bash
npm run dev        # Vite dev server on :5173, proxies /v1 to :8000
npm run typecheck  # tsc --noEmit — the only frontend guard; there is no test runner
npm run build
```

PDF report export (`app/reports.py`) needs one extra dependency, installed
without its own so an LGPL transitive package stays out — `requirements.txt`
explains why:

```bash
pip install --no-deps reportlab==4.2.5
```

There is no linter and no formatter configured. `npm run typecheck` is the sole automated check on
the frontend, so UI behaviour has to be verified by actually opening it — `execution_steps.md` §9.4
records two overlay bugs that typechecked cleanly and were still completely broken, and §9.21 adds a
third: a CSS rule that silently disabled every border-colour utility in the app.

### Frontend conventions, all three enforceable by grep

**No component names a raw colour.** `index.css` defines one palette twice — light
and dark — behind semantic tokens (`bg-surface`, `border-line`, `text-muted`,
`bg-high-soft`), and components use only those. A component that never writes
`slate-300` cannot be right in one theme and wrong in the other, which is what
the old scattering of `dark:` variants kept getting wrong. Anything added to
`@theme` must be `var(--c-*)` so both themes resolve at use time.

**Nothing in `index.css` may sit outside a layer.** Tailwind v4 puts its own
rules in cascade layers and *unlayered* CSS beats all of them — a bare
`* { border-color: … }` at the top level overrode `border-transparent` and
`border-accent` everywhere, and the only symptom was a tab underline in the
wrong grey. Base rules go in `@layer base`.

**No model name reaches the screen.** `useReportStream` drops the name the
`start` event carries and `HealthResponse` omits `llm_model`/`embedding_model`
from the TypeScript type, so the name is unreachable from the client rather than
merely unrendered. `grep -rn model frontend/src` should return comments only.

**Upload prefixes are display-stripped, never shown.** `app/api.py` stores
uploads as `a_<name>`/`b_<name>` so two files with the same name cannot collide
on disk. `lib/docNames.ts` is the single place that turns those back into
labels — the real names when they differ, `old_`/`revised_` when they are the
same — and every surface that shows a filename goes through it, including the
`filename` row of the metadata table, whose *value* carries the prefix too.

### The side-by-side view has one hard guarantee — do not weaken it

`app/diff/worddiff.py` matches every word of A against every word of B once, for
the whole document, and `render.build_document_view` is a *projection* of that
matching. The guarantee is:

> a word is presented as unchanged **only** when it is matched to an identical
> word in the other document.

Rows place highlights; they cannot add or remove one. **Nothing on this path may
suppress a highlight.** The previous design did — a block-pairwise diff, vetoed
by a stream diff, on top of an n-gram rule that un-marked any run reappearing
elsewhere in the other document — and because a subtractive rule can only
produce *missed* differences, it hid 1 726 words of one contract pair behind
unchanged styling. `execution_steps.md` §9.15 is the full RCA. If a move, a
re-segmentation or a reflow is producing noise, fix the **matching**; do not add
a pass that un-marks text.

The check that catches a regression is in `tests/test_render.py`
(`assert_unmarked_text_agrees`) and needs no annotated corpus: the text the left
pane styles as unchanged must equal the text the right pane styles as unchanged.

**The ChangeSet must not disagree with it.** `diff_documents` builds the change
list from a 1:1 block assignment, which cannot express re-segmentation and so
reports a delete plus an insert for text present in both documents.
`diff/reconcile.py` drops those against the matching, in `compare_documents`
before the AI layer runs — otherwise the AI report analyses changes the viewer
does not show, which is what §9.18 was reported as. It only ever removes; it
never invents. Do not move it after enrichment, and do not let a new consumer
read `diff_documents` output directly.

**Draftable is the viewer's specification, and it can be measured rather than
guessed.** Its `changes.json` — fetched by the comparison viewer from
`diff-api.draftable.com/comparisons-ng/.../changes.json`, reachable by running a
comparison at `api.draftable.com/widgets/redline-online-tool` and reading the
page's resource list — is its complete change model. `execution_steps.md` §9.16
records the method and what it established: highlighting is **character-level
with semantic cleanup and no word-boundary snapping**, moves are **not**
detected (hence `config.VIEW_DETECT_MOVES` defaults off), and numbers are not
canonicalised. Check against it before changing display granularity.

Two traps §9.16 hit, both worth avoiding again: a broad `except` around the view
builder turns a bug into silently coarser output rather than a failure (it is
`except ValueError` for that reason — do not widen it), and tests written
against whole-word highlighting read a *correct* character-level result as a
missed change.

### Building a token stream is the expensive part, and it is cached

Not the matching — measured on `contracts/nj_terms_2019-10 → 2021-12`, building
the two streams is **4.00s** against **0.28s** to match them, because
`build_block_token_stream` re-normalises every block and recovers its
raw↔normalised index map with `difflib`. Four call sites want a matching (viewer,
similarity, reconciliation, `align._match_nm`), so `stream.py` caches both the
streams and the matchings, keyed on **content**. Keep it that way: each call site
builds its own stream, so there is no object identity to key on, and a stale
stream marks the wrong characters with no visible symptom. `detect_moves` is part
of the matching key for the same reason.

### PDF geometry: use the advance box, never `size`

`FPDFText_GetFontSize` reports the size *before* the text matrix, so a producer
that scales through the matrix reports **1.0 for 12pt text** — every glyph on
`contracts/ca_gtc_2006-03.pdf` does. Any threshold of the form `fraction * size`
collapses to a fraction of a point. This caused two separate defects (fabricated
word spaces, and every line becoming its own paragraph). `_Char.ax0/ax1/asize`
carry the **advance** box from `FPDFText_GetLooseCharBox`, which is measured in
page units and is what word-gap and paragraph-gap thresholds must scale by.
`x0`/`x1` remain the *ink* box and are what highlight rectangles use.

### The risk floor decides what the model spends its time on

`_apply_budget` ranks material changes by `risk.risk_floor` and cuts at
`LLM_MAX_ENRICHED` (60). Grammar-constrained generation runs at ~15 tok/s here —
unconstrained decoding of the same model on the same card is 38–46, so ~60% of
the runtime is the GBNF sampler, not the GPU (§9.20) — and on a 270-change pair
the floor is therefore not advisory: it *is* the selection, and a wrong floor
costs a real change its analysis. Two rules exist because of that, both in `risk.py` and both
with the measurement in `execution_steps.md` §9.19:

- A change whose sides are identical once whitespace is removed floors `low`
  (`_whitespace_only`; `CODE_SEMANTIC` excluded — indentation is content). Five
  space-inference artifacts such as `the Director` → `theDirector` were floored
  **high** by "termination clause touched" and displaced a genuinely new clause.
  This is not suppression: the change keeps its place in the ChangeSet, the
  Changes tab and the side-by-side highlight, where it is real.
- A one-sided change floors high as *"a clause carrying a prohibition or
  exception was introduced/withdrawn"*, not as a polarity flip.
  `negation_changed` is satisfied trivially when one side is empty.

Floor reasons are user-facing twice over: they go into the prompt, and the model
repeats them to the reviewer as justification. A reason that misdescribes the
change becomes a false statement in the report.

### The AI report states no counts and no percentages

Not a style rule — the numbers it used to print all described the **queue**, not
the documents: entries shown of entries held, changes analysed of changes found,
generation progress. Every one read as a coverage score for an analysis that is
deliberately a triage of the highest-risk changes rather than an exhaustive pass,
so the page's most prominent figures were also its most misleading. The tally
belongs to the Changes tab, which is the surface that means it; the AI report
owes the reader a judgement.

This holds in three places that must stay in step — `ReportView.tsx` (filters,
summary card, stream progress, and the tab label in `App.tsx`),
`reports._ai_section` / `_summary_block` for the PDF, and any new consumer. The
fields themselves (`analysed_count`, `total_changes`, `theme_counts`, the
stream's `done`/`total`) are still carried by the API and still drive *logic* —
which filters are live, which phase the stream is in — they are simply not
rendered. Progress is shown as an indeterminate bar (`.bar-indeterminate`) for
the same reason: a bar that fills to a fraction is a percentage.

### The GPU is emptied on both sides of a report

`ai.llm.free_vram()` runs before the first generation and again once the summary
is written (`config.LLM_FREE_VRAM_BEFORE` / `_AFTER`, both default on), and the
second call is in a `finally` so a failed report cannot leave the card occupied.

This is throughput, not hygiene. The 4B model with an 8192-token KV cache sits at
**~3.4 GB of 4 GB**, so a few hundred megabytes held by anything else pushes
layers back to the CPU — a cliff, not a gradient, and far more expensive than the
~8s model reload the release costs. Measured on `nj_terms_2019-10 → 2021-12`, the
deterministic pass leaves **578 MiB** resident before enrichment starts (a
llama.cpp CUDA context is allocated even for a CPU-only embedding model), and the
card reads 152 MiB once the report is written.

`LLM_KV_CACHE_TYPE=q8_0` exists for the same reason and **not** for speed: it
frees 546 MiB, and on the grammar-constrained path it measured no faster than
`f16` (§9.20). Do not restate the unconstrained +13% figure as a report speedup.

Two ordering consequences, both deliberate: the sweep before generation passes
`keep=provider` so it does not unload the model that is about to run, and
entailment (Layer 4, DeBERTa on CPU) was moved **after** the summary so the two
models are never resident together. Nothing in the summary reads an entailment
verdict, so the order is free to change.

### AI entries never say "no analysis" without saying why

`AIEntry.analysis_state` (`analysed` / `abstained` / `deferred` / `unavailable`)
exists because `abstained=True` alone conflated the model declining with the
model never being shown the change — and the UI read 265 budget-deferred changes
as 265 failures to understand. Keep the UI, `reports._ABSTENTION_TEXT` and the
streamed payload in step. Only `abstained` means the model looked and declined.

`validator._quote_is_grounded` accepts verbatim, verbatim minus a trailing
ellipsis, and verbatim ignoring whitespace. Each relaxation was added because the
strict check rejected a **correct** quote (the length cap makes models elide;
the extractor reads `52:13D-13g` as `52: 13D-13g`). Grounding cannot be held to a
standard the extractor does not meet, and a badge that fires on correct quotes
teaches reviewers to ignore it. Fabrication and paraphrase still fail.

### `QUOTE_MAX_CHARS` is a backstop; it must never govern quote length

`maxLength` in the JSON schema is enforced by the **constrained sampler**. Within
a few characters of the cap, every English continuation is rejected for
overrunning it while a short CJK token still fits, so the model emits the correct
continuation in Chinese — measured at 160: three of twelve entries ended a
157-character verbatim quote with `官方容量在` ("official capacity in"), and the
validator then failed them. §9.19 has the table.

Quote length is governed by the **instruction**, not the grammar. `repair_quote`
trims a quote to its longest verbatim prefix when the tail is a cap artifact
(≥40 chars and ≥75% of the quote), and runs in `_assemble` **before** validation
so the badge and the quote never disagree. Raising the cap alone fixes nothing —
the pathology recurs at whatever cap the model wants to exceed.

### L6 regeneration only ever improves an entry

`_regenerate_failed` re-prompts a failed batch once with `ValidationReport.
feedback()` as a CORRECTIONS block. The regenerated entry replaces the original
**only if it validates**; otherwise the first is restored. Keep that direction —
a retry that can install a worse answer is not a retry, it is a coin flip. One
extra generation per **batch**, never per entry: at ~16 tok/s a per-entry retry
doubles a bad report's runtime. `validation_regenerations` / `validation_recovered`
stay separate from `regenerations`, which counts retries after a *truncated*
response — a budget problem, not a grounding one.

### Accuracy claims

`execution_steps.md` §9 is unusually careful about which numbers mean what, and that care is
load-bearing. The plan's headline accuracy gates are **unmeasured**, not met: they need annotated
corpora that do not exist. Reported figures are precision- and diversity-oriented, or measured
against a synthetic edit vocabulary. Do not restate them as accuracy results, and preserve the
hedging when editing those docs.

## The corpus is documentation, not just data

`real_world_corpus/README.md` and `real_world_corpus/contracts/README.md` are the most
information-dense files here. Read both before touching anything in the corpus or before designing
comparison logic — they record *why each file is present* and what class of failure it exposes.
Never delete or re-arrange corpus files based on filename alone; the pairing convention (shared
stem before the version marker) is load-bearing.

Layout, and what each directory is for:

| Directory | Files | Purpose |
|---|---|---|
| `contracts/` | 21 | CA GTC (12 editions 1999→2025) + NJ Terms (3 editions) = real version chains; plus 6 unpaired amendments kept for their producers (MS Word, ABBYY scans, Distiller) |
| `legislation/` | 4 | Two bills, introduced vs enrolled. `118hr815` is a gut-and-replace; `117hr3684` is 1249pp and is an intentional over-limit rejection fixture |
| `statutes/` | 5 | Two US Code sections × two annual editions (cross-producer: iText 5 vs 7), plus a 326-page performance fixture |
| `regulations/` | 2 | 21 CFR 11, 2019 vs 2023 — also cross-producer |
| `tax_forms/` | 4 | 1040 / 1065, 2022 vs 2023 — Adobe Designer XFA-era forms with checkboxes |
| `research_papers/` | 6 | arXiv v1/vN pairs; the **only** LaTeX/pdfTeX files here, and the only ones with CM math fonts |
| `scanned/` | 3 | `patriot_act_A_native` vs `_B_scanned` — same law, born-digital vs scanned-with-vendor-OCR; plus one 1856 scan with genuinely text-free pages |

### The highest-value fixture

`scanned/patriot_act_A_native.pdf` vs `_B_scanned.pdf` is the **only pair carrying ground truth**:
they are the same public law, so *every* reported change is an artifact by construction, and the
pair is offset by one page (A has a cover sheet B lacks). Ranked second, `contracts/ca_gtc_2006-03`
→ `2007-03` yields three changes — few enough to hand-verify every one.

No file in the corpus carries change annotations, so the corpus measures **input diversity**, not
accuracy. Do not present numbers derived from it as accuracy results.

## Prior-art measurements

Both READMEs contain per-pair baseline tables (pages, runtime, similarity, change counts) produced
by a pipeline called DiffDoc — `compare_documents()`, `scripts/bench_real_corpus`,
`docs/model_decisions.md`, `pdf_test_corpus_100files/`, `DIFFDOC_MAX_PAGES`. **None of that code is
in this repository.** Treat those references as historical context and regression targets, not as
things you can run here. If a task involves reproducing them, ask where the DiffDoc source lives
rather than assuming a path.

The most transferable findings recorded there, which any new implementation will re-encounter:

- Multi-column reading order: govinfo sets columns ~9pt apart; a 12.2pt gutter threshold silently
  reads every statute/CFR page as single-column and turns the scrambled block order into "moves".
- Real documents hyphenate across line breaks (129–169 broken words in a five-page CFR section);
  each becomes a phantom word-level change once text reflows.
- Font names are unstable across producers — differences whose entire content is a PDF object
  number (`Type3 (1767 0 R)` → `Type3 (1847 0 R)`) are not content changes.
- A scan's embedded vendor OCR layer beat re-recognising it (0.9397 vs 0.9259 word-F1) and saved
  ~15s/page; such text should still be marked as machine-read, not native.

## Licensing constraint

Provenance is mixed and the distinction matters before anything is redistributed, republished, or
uploaded to a third-party service:

- `legislation/`, `statutes/`, `regulations/`, `tax_forms/`, `scanned/` — US federal government
  works, public domain under 17 U.S.C. §105.
- `research_papers/` — third-party copyrighted arXiv PDFs, kept as local test input only.
- `contracts/` — state and municipal **public records**, which is not the same as public domain;
  several contain vendor- and law-firm-authored text.

Default to local use. Do not add corpus files to any publicly published output without checking the
provenance tables in the two READMEs.
