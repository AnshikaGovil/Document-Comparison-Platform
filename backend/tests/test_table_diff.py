"""C16 — table diff.

The property under test is the one `design_document.md` §4.2.1 names as the
reason the component exists:

> Tables are 2-D; a linear diff on serialized cells reports an entire table as
> changed when one column is inserted.

So the load-bearing tests are the *insertion* ones: adding a column or a row must
cost one change, not one per cell.
"""

from __future__ import annotations

import pytest

from app.diff.tables import align_columns, align_rows, diff_grids

HEADER = ["Line", "Description", "2022 Amount"]

GRID_A = [
    HEADER,
    ["1", "Wages, salaries, tips", "50000"],
    ["2a", "Tax-exempt interest", "120"],
    ["2b", "Taxable interest", "340"],
    ["3a", "Qualified dividends", "900"],
]


def _with_column(grid, header, values, at=2):
    out = []
    for i, row in enumerate(grid):
        new = list(row)
        new.insert(at, header if i == 0 else values[i - 1])
        out.append(new)
    return out


def test_identical_tables_report_nothing():
    r = diff_grids(GRID_A, [list(row) for row in GRID_A])
    assert r.cell_changes == []
    assert r.similarity() == 1.0


def test_single_cell_edit_is_one_change():
    b = [list(row) for row in GRID_A]
    b[1][2] = "55000"
    r = diff_grids(GRID_A, b)
    assert len(r.cell_changes) == 1
    c = r.cell_changes[0]
    assert c.kind == "cell_modified"
    assert (c.before, c.after) == ("50000", "55000")


def test_inserted_column_costs_one_change_not_one_per_cell():
    """The headline C16 behaviour. A linear diff over serialized cells reports
    every row here; the correct answer is a single column insertion."""
    b = _with_column(GRID_A, "2021 Amount", ["48000", "100", "300", "850"])
    r = diff_grids(GRID_A, b)

    kinds = r.summary()
    assert kinds.get("column_inserted") == 1, kinds
    assert kinds.get("cell_modified", 0) == 0, (
        "shifting a column must not make every surviving cell look modified"
    )
    assert len(r.cell_changes) == 1


def test_deleted_column_costs_one_change():
    b = [row[:2] for row in GRID_A]
    r = diff_grids(GRID_A, b)
    assert r.summary().get("column_deleted") == 1
    assert r.summary().get("cell_modified", 0) == 0


def test_inserted_row_costs_one_change():
    b = [list(row) for row in GRID_A]
    b.insert(2, ["1a", "Household employee wages", "0"])
    r = diff_grids(GRID_A, b)
    assert r.summary().get("row_inserted") == 1
    assert r.summary().get("cell_modified", 0) == 0


def test_deleted_row_costs_one_change():
    b = [row for i, row in enumerate(GRID_A) if i != 3]
    r = diff_grids(GRID_A, b)
    assert r.summary().get("row_deleted") == 1
    assert r.summary().get("cell_modified", 0) == 0


def test_reordered_rows_match_by_key_not_position():
    """Row identity is the key column. A table whose rows were reordered has
    not had every cell rewritten."""
    b = [GRID_A[0], GRID_A[3], GRID_A[1], GRID_A[2], GRID_A[4]]
    r = diff_grids(GRID_A, b)
    assert r.summary().get("cell_modified", 0) == 0, r.summary()


def test_column_insert_plus_cell_edit_are_reported_separately():
    b = _with_column(GRID_A, "2021 Amount", ["48000", "100", "300", "850"])
    b[1][3] = "55000"  # the 2022 column, now shifted right by one
    r = diff_grids(GRID_A, b)
    kinds = r.summary()
    assert kinds.get("column_inserted") == 1
    assert kinds.get("cell_modified") == 1


def test_column_alignment_survives_a_renamed_header():
    b = [list(row) for row in GRID_A]
    b[0] = ["Line", "Description", "2023 Amount"]
    mapping = align_columns(GRID_A, b)
    assert mapping.get(2) == 2, "a year change in a header must not orphan the column"


def test_row_alignment_returns_key_matched_pairs():
    b = [list(row) for row in GRID_A]
    b[2], b[3] = b[3], b[2]
    mapping = align_rows(GRID_A, b)
    assert mapping[2] == 3 and mapping[3] == 2


def test_empty_or_missing_grid_degrades_quietly():
    assert diff_grids([], GRID_A).cell_changes == []
    assert diff_grids(GRID_A, []).cell_changes == []


def test_headerless_table_falls_back_to_content_matching():
    a = [["", ""], ["alpha", "1"], ["beta", "2"]]
    b = [["", ""], ["alpha", "1"], ["beta", "3"]]
    r = diff_grids(a, b)
    assert r.summary().get("cell_modified") == 1


@pytest.mark.corpus
def test_tax_form_tables_extract_and_compare(corpus_dir):
    """`plan.md` §6.2 routes the C16 gate at `tax_forms/`. These are XFA-era
    Adobe Designer forms — the hardest table extraction in the corpus."""
    from app.diff.tables import grid_of
    from app.parsers import parse

    a_path = corpus_dir / "tax_forms" / "f1040_2022.pdf"
    b_path = corpus_dir / "tax_forms" / "f1040_2023.pdf"
    if not (a_path.exists() and b_path.exists()):
        pytest.skip("tax_forms pair not present")

    doc_a = parse(a_path)
    doc_b = parse(b_path)
    grids_a = [grid_of(b) for b in doc_a.blocks if b.type.value == "table"]
    grids_a = [g for g in grids_a if g]

    assert grids_a, "no tables extracted from f1040_2022.pdf"

    from app.diff.engine import diff_documents

    changes = diff_documents(doc_a, doc_b)
    table_changes = [c for c in changes if c.type.value == "table_change"]
    # The two years genuinely differ, so some table change is expected; the
    # assertion that matters is that we did not report the entire grid.
    total_cells = sum(len(r) * max((len(x) for x in r), default=0) for r in grids_a)
    assert len(table_changes) < total_cells, (
        f"{len(table_changes)} table changes against {total_cells} cells — "
        "grid alignment is not doing its job"
    )
