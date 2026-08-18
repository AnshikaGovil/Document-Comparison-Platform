"""PDF table extraction via pdfplumber (`plan.md` §4.1, C4 secondary path).

`plan.md` picks pypdfium2 for text and geometry because it is fast, and
pdfplumber for tables because it "finds cell boundaries from ruling lines or
aligned text" — at roughly a tenth the speed. Using both is deliberate: speed on
the common path, fidelity on the hard path.

Because pdfplumber is ~10x slower, table extraction is **opt-in per document**
and page-bounded. A 300-page statute with no tables should never pay for this.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .. import config

log = logging.getLogger(__name__)

#: Below this, a detected "table" is usually a two-line address block or a
#: mis-detected column layout, and admitting it costs precision downstream.
MIN_ROWS = 2
MIN_COLS = 2


def extract_tables(
    path: Path, *, max_pages: int | None = None
) -> list[dict]:
    """Return `[{page, grid, bbox}]` for every table pdfplumber finds.

    Never raises: a PDF whose table layer defeats pdfplumber must degrade to
    text comparison, not fail the whole comparison.
    """
    try:
        import pdfplumber
    except ImportError:  # pragma: no cover
        log.info("pdfplumber not installed; table extraction skipped")
        return []

    limit = max_pages if max_pages is not None else config.TABLE_MAX_PAGES
    out: list[dict] = []
    try:
        with pdfplumber.open(str(path)) as pdf:
            for page_index, page in enumerate(pdf.pages):
                if limit and page_index >= limit:
                    break
                try:
                    found = page.find_tables()
                except Exception:  # noqa: BLE001 - per-page, keep going
                    continue
                for table in found:
                    try:
                        grid = table.extract()
                    except Exception:  # noqa: BLE001
                        continue
                    cleaned = _clean(grid)
                    if cleaned is None:
                        continue
                    out.append(
                        {
                            "page": page_index,
                            "grid": cleaned,
                            "bbox": tuple(float(v) for v in table.bbox),
                        }
                    )
    except Exception as exc:  # noqa: BLE001
        log.info("table extraction failed for %s: %s", path.name, exc)
        return []
    return out


def _clean(grid) -> list[list[str]] | None:
    if not grid:
        return None
    rows: list[list[str]] = []
    for row in grid:
        rows.append([(cell or "").strip().replace("\n", " ") for cell in row])
    rows = [r for r in rows if any(c for c in r)]
    if len(rows) < MIN_ROWS:
        return None
    if max((len(r) for r in rows), default=0) < MIN_COLS:
        return None
    return rows
