# Real-world corpus

Genuine, published PDFs downloaded from the open web, as a counterpart to
`pdf_test_corpus_100files/`.

**Why this exists.** The bundled corpus is 100% synthetic — all 100 files report
`producer = "ReportLab PDF Library"`, no file lacks a text layer, and no file was
produced by LaTeX. `CLAUDE.md` §8 caveat 1 therefore rules it a *functional /
regression fixture, not an accuracy benchmark*, and §12 leaves "source a real
benchmark corpus" open. These 22 files close part of that gap: they are real
documents, made by real tooling, with real version histories. 24 files, 10 pairs.

They do **not** by themselves make the §5 accuracy targets measurable — that
still needs ground-truth change annotations, which none of these carry. What they
do provide is real-world *input diversity*, which the synthetic corpus has none of.

## What makes these different from the synthetic corpus

| | synthetic corpus | this corpus |
|---|---|---|
| Producers | 1 (ReportLab) | 8 — Acrobat Distiller 4.0/21/22/24, pdfTeX, iText 2/5/7, Apache FOP, Designer 6.5, LuraDocument |
| Fonts | PDF base-14 only | + Computer Modern (CMMI, CMEX, CMBSY), Cheltenham, DeVinne, Bodoni, HelveticaNeue, MIonic |
| Pages without a text layer | 0 | yes — `scanned/ia_congressional_report_scan.pdf` p0, p3 |
| LaTeX-produced | none | 6 files (`research_papers/`) |
| Largest document | ~10 pages | 1249 pages |

## Contents

Pairing convention: files that share a stem before the version marker are a pair.
**`contracts/` is the exception** — six unrelated short contract amendments with no
pairs, kept for their producers and their scanned-with-OCR-layer provenance. See
`contracts/README.md`.

### `legislation/` — bills at two stages of passage
Real amendments made by Congress between introduction and enactment.

| File | Pages | Source |
|---|---|---|
| `118hr815_v1_introduced.pdf` / `_v2_enrolled.pdf` | 2 → 110 | govinfo `BILLS-118hr815{ih,enr}` |
| `117hr3684_v1_introduced.pdf` / `_v2_enrolled.pdf` | 1249 → 1039 | govinfo `BILLS-117hr3684{ih,enr}` (IIJA) |

`118hr815` is a **gut-and-replace**: a 2-page bill whose text was struck entirely and
replaced with 110 pages. DiffDoc scores it 0.002 similar, which is correct and is a
useful check that similarity does not flatter a total rewrite.

`117hr3684` is **over the 500-page design limit** and is rejected with a structured
`DocumentTooLargeError` — that is the fixture's purpose. Raise `DIFFDOC_MAX_PAGES`
to use it as a stress test.

### `statutes/` — one US Code section, two annual editions
| File | Source |
|---|---|
| `17USC107_{2018,2023}.pdf` | govinfo `USCODE-{year}-title17-chap1-sec107` (fair use) |
| `35USC101_{2018,2023}.pdf` | govinfo `USCODE-{year}-title35-...-sec101` (patentable subject matter) |
| `loc_statutes_vol1_326pp.pdf` | loc.gov — *Statutes at Large* vol. 1, unpaired |

Both pairs are **cross-producer**: the 2018 editions are iText 5.5.13, the 2023
editions iText 7.2.3. Same publisher, same document, different PDF generator — the
kind of incidental difference a diff tool must not report as content change.

`loc_statutes_vol1_326pp.pdf` has no counterpart. It is an Apache FOP rendering
(born-digital, despite the archival subject matter) kept as a **326-page
performance fixture** — the largest document that still fits under the 500-page
limit, where the synthetic corpus tops out around 10 pages.

### `regulations/` — one CFR part, two annual editions
`21CFR11_{2019,2023}.pdf` — FDA electronic records rule, from govinfo
`CFR-{year}-title21-vol1-part11`. Also cross-producer (iText 5 vs 7).

### `tax_forms/` — real forms with checkboxes, year over year
`f1040_{2022,2023}.pdf`, `f1065_{2022,2023}.pdf` from `irs.gov/pub/irs-prior/`.
Produced by Adobe Designer (XFA-era form tooling). This is the "form with
checkboxes" class §10 asks for and the synthetic corpus does not contain.

### `research_papers/` — arXiv author revisions
| Files | Pages | Notes |
|---|---|---|
| `attention_v{1,5}.pdf` | 15 → 15 | pdfTeX; CM math fonts |
| `bert_v{1,2}.pdf` | 14 → 16 | pdfTeX; heavy tables |
| `vit_v{1,2}.pdf` | 21 → 22 | pdfTeX; 38 figures/page-images |

These are the **only LaTeX-produced PDFs available to this project**. §8 caveat 3
notes the §4.1 LaTeX-detection heuristic can never fire on the synthetic corpus
because it has no Type1/CM fonts; these files have CMMI, CMEX and CMBSY, so it can.
They are also the first inputs on which the Phase-4 formula path produces output.

### `scanned/` — the OCR class, for real
| File | Notes |
|---|---|
| `patriot_act_A_native.pdf` | 132pp, Acrobat Distiller 4.0, **no images** — born digital |
| `patriot_act_B_scanned.pdf` | 131pp, iText 2.1.7, **one 953×1423 scan per page** + vendor OCR text |
| `ia_congressional_report_scan.pdf` | 74pp, 1856 Senate report, LuraDocument MRC scan |

`patriot_act_A` / `_B` are **the same public law** — Pub. L. 107-56, published
born-digital by GPO and separately scanned into the bound *Statutes at Large*
volume 115. Content is identical, so the correct answer is "no substantive
changes", and the pair is offset by one page (A has a cover sheet B lacks). It
exercises page alignment, native-vs-scanned handling, and OCR-noise tolerance
simultaneously, and no synthetic fixture can reproduce it.

`ia_congressional_report_scan.pdf` has **genuinely text-free pages** (p0, p3 carry
images and zero characters) alongside pages with a real, error-laden OCR layer —
`APFAIKS OF KANSAS` for *AFFAIRS*, `piihlic` for *public*, `tlieir` for *their*.
It is a single document, not a pair, so it serves as an ingestion/classification
and OCR fixture rather than a diff fixture.

## Measured behaviour

Every pair was run through `compare_documents()` on this machine. This is what the
pipeline currently does with them — a baseline to regress against, not a
correctness claim, since none of these files carry ground-truth annotations.

Reproduce with `uv run python -m scripts.bench_real_corpus`. The **after** column
is current; **before** is the same run prior to the accuracy audit recorded in
`docs/model_decisions.md` Part II, kept because the difference between the two is
the most useful thing this corpus has produced.

| Pair | Pages | Time | Similarity | Changes (before → after) | Notable |
|---|---|---|---|---|---|
| `statute-17USC107` | 5→5 | 5.1s | 0.882 | 75 → **40** | moves 34 → 1 |
| `statute-35USC101` | 1→1 | 0.9s | 0.601 | 36 → **27** | moves 13 → 0 |
| `regulation-21CFR11` | 5→6 | 2.7s | 0.813 | 124 → **74** | moves 63 → 4 |
| `taxform-1040` | 2→2 | 1.8s | 0.825 | 32 → 32 | 1 table, 2 format-only |
| `taxform-1065` | 5→6 | 5.1s | 0.884 | 47 → **36** | moves 14 → 1 |
| `paper-attention` | 15→15 | 6.0s | 0.852 | 157 → **116** | **5 formula**, 2 table, 2 image |
| `paper-bert` | 14→16 | 14.9s | 0.654 | 468 → **431** | similarity 0.558 → 0.654 |
| `paper-vit` | 21→22 | 14.8s | 0.924 | 445 → **174** | format-only 107 → 1, image 46 → 7 |
| `bill-118hr815` | 2→110 | 52.1s | 0.001 | 1576 → 1581 | gut-and-replace |
| `bill-117hr3684` | 1249→1039 | — | — | — | over-limit; rejected by design |
| `scanned-patriot` | 132→131 | 24.1s | 0.844 | 2359 → **1583** | image 131 → 0, format-only 645 → 0 |

### What this corpus found that no synthetic fixture could

1. **`scanned-patriot` is the only pair with ground truth, and it is worth more
   than the other nine combined.** The two files are the same public law, so every
   change reported on it is an artifact by construction. That single property
   drove most of the audit: it is what made 131 spurious figure inserts and 645
   phantom formatting changes visible as *defects* rather than as plausible output.

2. **The multi-column reading-order feature had never once fired on a real
   document.** govinfo sets two columns 9pt apart; the gutter threshold was 12.2pt.
   Every statute and CFR page was read as single-column with its blocks
   interleaved, and the aligner could only resolve the scrambled sequence as
   moves. The synthetic corpus, being ReportLab output with generous gutters,
   detected its columns correctly and hid the bug completely.

3. **Real documents hyphenate across line breaks; ReportLab output does not.**
   `21CFR11_2019` breaks 129 words in five pages, `17USC107_2018` breaks 169.
   Every one is a phantom word-level change as soon as the revision reflows.

4. **Cross-producer pairs expose font names as unstable identifiers.** `paper-vit`
   reported 128 formatting changes whose entire content was a PDF object number
   (`Type3 (1767 0 R)` → `Type3 (1847 0 R)`).

5. **The formula path produces output for the first time.** `paper-attention`
   yields formula changes at all — Phase 4 had only ever been exercised against
   `scripts/make_formula_fixtures` output, never a real LaTeX PDF.

6. **A scan's own OCR layer beats re-recognising it.** Scored against the
   born-digital text of the same pages (`scripts/bench_vendor_ocr.py`), the
   vendor's embedded layer reaches 0.9397 word-F1 against DiffDoc's own 0.9259 —
   so reading the embedded text is right on measurement, not just on principle,
   and saves 15s per page. Those blocks are now marked `source="ocr"` so the
   manifest says the text was machine-read; the ~1185 remaining text replaces on
   that pair are the vendor's misreadings (`FISA`→`EISA`, `Intercept`→`Interrupt`)
   and are real differences between the two files.

## Licensing / provenance

| Source | Status |
|---|---|
| govinfo.gov (bills, US Code, CFR, Statutes at Large) | US Government works — public domain, 17 U.S.C. §105 |
| irs.gov | US Government work — public domain |
| arXiv.org | Copyright the respective authors. Downloaded for local evaluation. Redistribution depends on each paper's licence — check before republishing. |
| archive.org (1856 Senate report) | Pre-1929 US Government publication — public domain |
| `contracts/` — LA City Clerk, WA Ecology ezView, City of Beaumont CA | **State and municipal** public records, *not* federal works. Openly published, but §105 does not apply and several contain vendor- and law-firm-authored text. Local test input only — see `contracts/README.md`. |

Everything except the arXiv papers **and `contracts/`** is a US Government work and
freely redistributable. The arXiv PDFs are third-party copyrighted material kept
here only as local test input; the contracts are public records, which is not the
same thing as public domain.

## Reproducing the download

Every file came from a stable public URL; no login, no API key. The URL for each is
given by the source column above, following these patterns:

```
https://www.govinfo.gov/content/pkg/BILLS-<congress><type><num><ver>/pdf/....pdf
https://www.govinfo.gov/content/pkg/USCODE-<year>-title<n>/pdf/....pdf
https://www.govinfo.gov/content/pkg/CFR-<year>-title<n>-vol<v>/pdf/....pdf
https://www.govinfo.gov/content/pkg/PLAW-<congress>publ<n>/pdf/....pdf
https://www.govinfo.gov/content/pkg/STATUTE-<vol>/pdf/STATUTE-<vol>-Pg<page>.pdf
https://www.irs.gov/pub/irs-prior/f<form>--<year>.pdf
https://arxiv.org/pdf/<id>v<n>
```

## Sources that did not work out

Recorded so the next person does not repeat the search:

- **SEC EDGAR** — full-text search returns 0 PDF exhibits across 300 hits; the index
  covers `.htm`/`.txt` only, and modern contract exhibits are HTML. EDGAR is not a
  source of contract PDFs.
- **OPM federal CBA database** (`opm.gov/cba`) — real collective bargaining
  agreements, but the document API returns 401 without authentication.
- **Fannie Mae uniform instruments** — published as Word, not PDF.
- **State Dept. TIAS** — signed international agreements, some scanned, but
  `state.gov` served an HTML interstitial instead of the PDF to a scripted client.
- **HUD forms** — 403 to scripted clients.

Consequence: **no genuine commercial contract pairs are present.** The "legal
document" classes here are legislation, statute, and regulation. Publicly
downloadable commercial contracts with a matching amendment, both as PDF, were not
found; sourcing them likely needs a licensed dataset such as CUAD.
