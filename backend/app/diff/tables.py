"""C16 — table diff via two-stage grid alignment (`design_document.md` §4.2.1).

    Tables are 2-D; a linear diff on serialized cells reports an entire table as
    changed when one column is inserted.

That sentence is the whole justification. The fix is to recover the grid
correspondence *before* comparing any text:

**Stage 1 — align the grid.**
  Columns are matched by header similarity, rows by key-column similarity, both
  via Hungarian assignment on a similarity matrix (`scipy.optimize`). Unmatched
  columns/rows become column/row insertions and deletions — one change each,
  not one per cell.

**Stage 2 — diff matched cells.**
  Only cells whose row *and* column both matched are compared, so a shifted
  column contributes zero cell changes.

The row key is the first column by default. That is the convention in the
tax forms this is tested against (`tax_forms/f1040_*`), where the leading column
is the line-item label and is what a human uses to find the corresponding row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import config
from ..changeset import Change, ChangeType, Side
from ..ndm import Block

Grid = list[list[str]]


# --------------------------------------------------------------------------
# Grid access
# --------------------------------------------------------------------------


def grid_of(block: Block) -> Grid | None:
    """The 2-D cell grid a table block carries, or None if it has none.

    Parsers store it in `attrs["grid"]` as a list of rows of cell strings.
    A table block without a grid degrades to ordinary text comparison — honest,
    and better than pretending to a structure we did not extract.
    """
    grid = (block.attrs or {}).get("grid")
    if not isinstance(grid, list) or not grid:
        return None
    out: Grid = []
    for row in grid:
        if not isinstance(row, list):
            return None
        out.append([str(c or "").strip() for c in row])
    return out or None


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _similarity(a: str, b: str) -> float:
    """Token-set Jaccard, with exact match short-circuited to 1.0."""
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return 1.0
    if not na or not nb:
        return 0.0
    ta, tb = set(na.split()), set(nb.split())
    return len(ta & tb) / len(ta | tb)


def _column(grid: Grid, index: int) -> list[str]:
    return [row[index] if index < len(row) else "" for row in grid]


def _n_cols(grid: Grid) -> int:
    return max((len(r) for r in grid), default=0)


# --------------------------------------------------------------------------
# Stage 1 — Hungarian assignment over headers and row keys
# --------------------------------------------------------------------------


def _assign(
    a_items: list[list[str]], b_items: list[list[str]], threshold: float
) -> dict[int, int]:
    """Best one-to-one matching between two sequences of string vectors."""
    if not a_items or not b_items:
        return {}

    cost = np.zeros((len(a_items), len(b_items)), dtype=float)
    for i, av in enumerate(a_items):
        for j, bv in enumerate(b_items):
            pairs = list(zip(av, bv))
            sim = (
                sum(_similarity(x, y) for x, y in pairs) / len(pairs)
                if pairs
                else 0.0
            )
            cost[i, j] = 1.0 - sim

    rows, cols = linear_sum_assignment(cost)
    return {
        int(i): int(j)
        for i, j in zip(rows, cols)
        if (1.0 - cost[i, j]) >= threshold
    }


#: How much of a column's identity is its header versus its contents.
#: Header-only matching is too brittle for the case this is most needed on:
#: annual form editions label a column by year, so `2022 Amount` vs
#: `2023 Amount` scores 0.33 on token overlap and the column is orphaned — even
#: though the two columns hold obviously corresponding data. Blending in the
#: body recovers it, while keeping the header decisive when bodies are similar
#: to each other (the common case in a wide numeric table).
HEADER_WEIGHT = 0.55


def align_columns(grid_a: Grid, grid_b: Grid) -> dict[int, int]:
    """Match columns on a blend of header text and column contents."""
    ca, cb = _n_cols(grid_a), _n_cols(grid_b)
    if ca == 0 or cb == 0:
        return {}

    head_a = [grid_a[0][i] if i < len(grid_a[0]) else "" for i in range(ca)]
    head_b = [grid_b[0][j] if j < len(grid_b[0]) else "" for j in range(cb)]
    body_a = [_column(grid_a, i)[1:13] for i in range(ca)]
    body_b = [_column(grid_b, j)[1:13] for j in range(cb)]

    has_headers = any(head_a) and any(head_b)

    cost = np.zeros((ca, cb), dtype=float)
    for i in range(ca):
        for j in range(cb):
            body_pairs = list(zip(body_a[i], body_b[j]))
            body_sim = (
                sum(_similarity(x, y) for x, y in body_pairs) / len(body_pairs)
                if body_pairs
                else 0.0
            )
            if has_headers:
                sim = (
                    HEADER_WEIGHT * _similarity(head_a[i], head_b[j])
                    + (1.0 - HEADER_WEIGHT) * body_sim
                )
            else:
                sim = body_sim
            cost[i, j] = 1.0 - sim

    rows, cols = linear_sum_assignment(cost)
    mapping = {
        int(i): int(j)
        for i, j in zip(rows, cols)
        if (1.0 - cost[i, j]) >= config.TABLE_HEADER_MATCH_MIN
    }
    if mapping:
        return mapping

    # Last resort: positional. Reporting nothing matched would turn a
    # cosmetically-identical table into a whole-table rewrite.
    return {i: i for i in range(min(ca, cb))}


def align_rows(
    grid_a: Grid, grid_b: Grid, key_col: int = 0, *, skip_header: bool = True
) -> dict[int, int]:
    """Match rows by their key column, then by full-row content as a fallback."""
    start = 1 if skip_header else 0
    idx_a = list(range(start, len(grid_a)))
    idx_b = list(range(start, len(grid_b)))
    if not idx_a or not idx_b:
        return {}

    def key(grid: Grid, r: int) -> list[str]:
        row = grid[r]
        return [row[key_col] if key_col < len(row) else ""]

    keyed_a = [key(grid_a, r) for r in idx_a]
    keyed_b = [key(grid_b, r) for r in idx_b]

    if any(k[0] for k in keyed_a) and any(k[0] for k in keyed_b):
        raw = _assign(keyed_a, keyed_b, config.TABLE_ROWKEY_MATCH_MIN)
        if raw:
            return {idx_a[i]: idx_b[j] for i, j in raw.items()}

    full_a = [grid_a[r] for r in idx_a]
    full_b = [grid_b[r] for r in idx_b]
    raw = _assign(full_a, full_b, config.TABLE_ROWKEY_MATCH_MIN)
    return {idx_a[i]: idx_b[j] for i, j in raw.items()}


# --------------------------------------------------------------------------
# Stage 2 — cell diff
# --------------------------------------------------------------------------


@dataclass
class CellChange:
    row_a: int | None
    row_b: int | None
    col_a: int | None
    col_b: int | None
    before: str
    after: str
    kind: str  # cell_modified | row_inserted | row_deleted |
    #            column_inserted | column_deleted


@dataclass
class TableDiffResult:
    cell_changes: list[CellChange] = field(default_factory=list)
    rows_a: int = 0
    rows_b: int = 0
    cols_a: int = 0
    cols_b: int = 0
    matched_cells: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.cell_changes)

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.cell_changes:
            out[c.kind] = out.get(c.kind, 0) + 1
        return out

    def similarity(self) -> float:
        """Fraction of comparable cells that agree."""
        denom = self.matched_cells + len(
            [c for c in self.cell_changes if c.kind == "cell_modified"]
        )
        if denom == 0:
            return 1.0
        return self.matched_cells / denom


def diff_grids(grid_a: Grid, grid_b: Grid, *, key_col: int = 0) -> TableDiffResult:
    result = TableDiffResult(
        rows_a=len(grid_a), rows_b=len(grid_b),
        cols_a=_n_cols(grid_a), cols_b=_n_cols(grid_b),
    )
    if not grid_a or not grid_b:
        return result

    col_map = align_columns(grid_a, grid_b)
    row_map = align_rows(grid_a, grid_b, key_col=key_col)

    # Whole-column insert/delete: ONE change each, not one per cell. A linear
    # diff reports the entire table here, which is the defect C16 exists to fix.
    for i in range(result.cols_a):
        if i not in col_map:
            result.cell_changes.append(
                CellChange(None, None, i, None,
                           before=" | ".join(_column(grid_a, i)[:6]), after="",
                           kind="column_deleted")
            )
    matched_b_cols = set(col_map.values())
    for j in range(result.cols_b):
        if j not in matched_b_cols:
            result.cell_changes.append(
                CellChange(None, None, None, j,
                           before="", after=" | ".join(_column(grid_b, j)[:6]),
                           kind="column_inserted")
            )

    for r in range(1, result.rows_a):
        if r not in row_map:
            result.cell_changes.append(
                CellChange(r, None, None, None,
                           before=" | ".join(grid_a[r]), after="",
                           kind="row_deleted")
            )
    matched_b_rows = set(row_map.values())
    for r in range(1, result.rows_b):
        if r not in matched_b_rows:
            result.cell_changes.append(
                CellChange(None, r, None, None,
                           before="", after=" | ".join(grid_b[r]),
                           kind="row_inserted")
            )

    # Header row is always compared position-wise through the column map.
    all_row_pairs = [(0, 0)] if grid_a and grid_b else []
    all_row_pairs += sorted(row_map.items())

    for ra, rb in all_row_pairs:
        if ra >= len(grid_a) or rb >= len(grid_b):
            continue
        for ca, cb in sorted(col_map.items()):
            va = grid_a[ra][ca] if ca < len(grid_a[ra]) else ""
            vb = grid_b[rb][cb] if cb < len(grid_b[rb]) else ""
            if _norm(va) == _norm(vb):
                result.matched_cells += 1
            else:
                result.cell_changes.append(
                    CellChange(ra, rb, ca, cb, before=va, after=vb,
                               kind="cell_modified")
                )
    return result


# --------------------------------------------------------------------------
# Integration with the ChangeSet
# --------------------------------------------------------------------------


def table_changes(
    block_a: Block, block_b: Block, *, change_id: str, section_path: list[str]
) -> list[Change]:
    """Emit `table_change` entries for one aligned pair of table blocks.

    One Change per cell/row/column edit, all carrying the same table block ids,
    so the UI can scope a table view to them (`plan.md` FE-3.3).
    """
    ga, gb = grid_of(block_a), grid_of(block_b)
    if ga is None or gb is None:
        return []

    result = diff_grids(ga, gb)
    out: list[Change] = []
    for n, cell in enumerate(result.cell_changes):
        out.append(
            Change(
                change_id=f"{change_id}_t{n:03d}",
                type=ChangeType.TABLE_CHANGE,
                granularity="cell",
                before=Side(block_ids=[block_a.block_id], text=cell.before,
                            order=block_a.order),
                after=Side(block_ids=[block_b.block_id], text=cell.after,
                           order=block_b.order),
                section_path=section_path,
            )
        )
    return out
