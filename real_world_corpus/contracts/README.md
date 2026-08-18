# Contracts — real documents, in genuine version pairs

Two version chains of real government contract documents, plus six standalone
short amendments. This fills the class the corpus claimed to cover and did not:
`pdf_test_corpus_100files/legal_contracts/` has 20 contract files and **every one
is ReportLab output**, so nothing here had ever seen a real contract.

## 1. California General Terms and Conditions — 12 editions, 1999→2025

The GTC is the terms-and-conditions exhibit incorporated into California state
service contracts. DGS publishes each revision as a dated edition of the **same
document**, which is exactly what a diff tool needs and what almost nothing on
the open web provides.

| file | pp | edition |
|---|---|---|
| `ca_gtc_1999-01.pdf` … `ca_gtc_2010-06.pdf` | 3–4 | GTC 199, 699, 800, 201, 103, 304, 1005, 306, 307, 610 |
| `ca_gtc_2017-04.pdf` | 5 | GTC 04/2017 |
| `ca_gtc_2025-02.pdf` | 5 | GTC 02/2025 |

Editions from 2003 on carry their code in the body text (`GTC 610`, `GTC 04/2017`),
which is how the naming was verified. The four oldest (`199`, `699`, `800`, `201`)
carry no internal marker, so their dates are **inferred from DGS's `MMYY`
filename convention** — consistent with every edition that can be checked, but
inferred rather than confirmed.

### Any two of them are a pair, with graded difficulty

Measured with `compare_documents`:

| pair | changes | similarity | character |
|---|---|---|---|
| `2006-03` → `2007-03` | **3** | 0.9972 | adjacent editions; verifiable by eye in seconds |
| `2017-04` → `2025-02` | **8** | 0.9203 | mixed content and formatting, 8 years apart |
| `2005-10` → `2010-06` | **10** | 0.8682 | moderate revision |
| `1999-01` → `2025-02` | **40** | 0.0000 | the document was restructured; near-total rewrite |

That ladder is the point. A three-change pair is small enough to hand-verify
every reported change, which is what makes this usable for judging *correctness*
rather than just watching a number move — the gap `CLAUDE.md` §8 caveat 1 and
`PROJECT_REQUIREMENTS.md` §12 both leave open.

## 2. New Jersey Standard Terms and Conditions — 3 editions, 20–26pp

The same document for a larger test. Recovered from the Wayback Machine, where
the PDF was revised in place at a stable URL.

| file | pp | producer |
|---|---|---|
| `nj_terms_2019-10.pdf` | 26 | Adobe PDF Library 11.0 |
| `nj_terms_2021-12.pdf` | 20 | Adobe PDF Library 21.7.131 |
| `nj_terms_2023-06.pdf` | 20 | Adobe PDF Library 22.2.223 |

| pair | changes | similarity |
|---|---|---|
| `2019-10` → `2021-12` | 240 | 0.5386 |
| `2021-12` → `2023-06` | 51 | 0.9067 |

The 2019→2021 pair is a substantial rewrite *and* a producer change; the
2021→2023 pair is an ordinary revision. Useful as the "real revision at
realistic length" case.

## 3. Six standalone amendments — 3–4pp, for producers and provenance

**Not pairs.** Each amends a different underlying contract. Kept for what they
are made of, not for comparison.

| file | pp | producer | source |
|---|---|---|---|
| `lax_terminal_amend4.pdf` | 4 | ABBYY Recognition Server | LA City Clerk CF 14-1064 |
| `lax_sita_kiosks_amend4.pdf` | 3 | ABBYY Recognition Server | LA City Clerk CF 17-0525 |
| `la_da5212_amend4.pdf` | 3 | Acrobat Distiller 19.0 | LA City Clerk CF 20-0602 |
| `la_harbor_legal_amend5.pdf` | 3 | Adobe Acrobat Pro DC 21 | LA City Clerk CF 22-0643 |
| `wsu_c2100076_amend2.pdf` | 3 | Adobe PDF Library 17.11 | WA Ecology ezView |
| `beaumont_psa_amend3.pdf` | 3 | Microsoft® Word 2016 | City of Beaumont CA |

Four producers the corpus lacked. **Microsoft Word** is the most significant —
probably the commonest way a real contract becomes a PDF, and previously absent.
**ABBYY Recognition Server** is not a typesetter but *scanning* software, so
those two files are page images carrying somebody else's OCR layer: four of the
six ingest as `hybrid` pages, not `native`, which exercises the provenance rule
that *"a scan's text layer is somebody's OCR, not native text"* — worth 776 of
the 2359 PATRIOT artifacts, and until now testable only against one 132-page
statute.

## A note on size

The request that prompted this was for 5–10 page contracts. The honest position:
**real contracts cluster either side of that band.** Full agreements with
complete terms run 20–85 pages (`cityclerk.lacity.org` CF 22-0302 is 38pp, CF
25-1336 is 85pp, both checked); standalone amendments run 3–4. The 5-page GTC
editions and the 20-page NJ editions bracket the target, and both are genuine
version pairs, which matters more than the page count.

## Provenance and rights — read before redistributing

The rest of `real_world_corpus/` is US **federal** government work, uncopyrightable
under 17 U.S.C. § 105. **Nothing in this directory is.** These are state and
municipal public records, several containing vendor- and law-firm-authored text.

- California GTC: DGS, via Wayback Machine captures of `dgs.ca.gov`.
- NJ Standard Terms: NJ Treasury, via Wayback captures of `nj.gov`.
- LA amendments: `cityclerk.lacity.org` public-records portal.
- `wsu_c2100076_amend2.pdf`: WA Dept. of Ecology ezView.
- `beaumont_psa_amend3.pdf`: City of Beaumont, CA council packet.

Freely downloadable public records are not public domain. Fine as local test
fixtures; do not assume the redistribution terms of the federal material in the
sibling directories.
