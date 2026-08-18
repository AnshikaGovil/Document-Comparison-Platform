"""C14 — anchored tree edit distance.

Gate from `plan.md` §6.2: edit-script F1 >= 0.95 on T1. The zero-distance and
heading-rename cases below are the anchor tests for that gate; the full T1 run
lives in `scripts/bench_corpus.py`.
"""

from __future__ import annotations

import time

import pytest

from app import config
from app.diff.structure import (
    TreeNode,
    build_structure_tree,
    structure_diff,
)
from app.parsers import parse

DOC_A = """# Master Agreement

This introductory paragraph is long enough to serve as a stable anchor.

## Delivery

Supplier shall deliver the Goods within thirty days of the Order Date.

## Payment

Buyer shall pay all undisputed invoices within forty-five days.
"""

DOC_B_HEADING_DEMOTED = """# Master Agreement

This introductory paragraph is long enough to serve as a stable anchor.

### Delivery

Supplier shall deliver the Goods within thirty days of the Order Date.

## Payment

Buyer shall pay all undisputed invoices within forty-five days.
"""

DOC_B_SECTION_ADDED = DOC_A + """
## Termination

Either party may terminate for convenience on ninety days notice.
"""


def test_identical_documents_have_zero_structural_distance(write):
    a = parse(write("a.md", DOC_A))
    r = structure_diff(a, a)
    assert r.distance == 0.0
    assert r.normalized_similarity() == 1.0
    assert not r.degraded


def test_heading_demotion_is_a_rename_not_a_delete_plus_insert(write):
    """`## Delivery` -> `### Delivery` must cost one rename (0.5), not a
    delete+insert of the subtree. Getting this wrong makes every heading-level
    tweak look like a section rewrite."""
    a = parse(write("a.md", DOC_A))
    b = parse(write("b.md", DOC_B_HEADING_DEMOTED))
    r = structure_diff(a, b)

    assert r.distance == pytest.approx(config.TED_COST_RENAME)
    assert r.normalized_similarity() > 0.9
    labels = {(c["label_a"], c["label_b"]) for c in r.changes}
    assert ("heading2", "heading3") in labels


def test_added_section_costs_its_nodes(write):
    a = parse(write("a.md", DOC_A))
    b = parse(write("b.md", DOC_B_SECTION_ADDED))
    r = structure_diff(a, b)

    assert r.distance > 0
    assert r.nodes_b > r.nodes_a
    assert 0.0 <= r.normalized_similarity() <= 1.0


def test_txt_yields_a_flat_tree(write):
    """TXT has no meaningful structure; R is defined but uninformative, and the
    scorer redistributes its weight (§4.7.1)."""
    a = parse(write("a.txt", "One line.\n\nAnother line.\n"))
    tree = build_structure_tree(a)
    assert all(n.is_leaf() for n in tree.children)


# --------------------------------------------------------------------------
# P2.7 decision gate (plan.md §4.3 / §6.4 C14 row)
# --------------------------------------------------------------------------
def _synthetic_tree(n_nodes: int) -> TreeNode:
    """A balanced-ish tree of roughly n_nodes, shaped like a document outline."""
    root = TreeNode(block_id="r", label="document")
    made = 1
    section = None
    while made < n_nodes:
        if section is None or len(section.children) >= 8:
            section = TreeNode(block_id=f"s{made}", label="heading2")
            root.children.append(section)
            made += 1
            continue
        section.children.append(TreeNode(block_id=f"p{made}", label="paragraph"))
        made += 1
    return root


@pytest.mark.slow
def test_zss_meets_the_latency_budget_at_the_configured_node_bound():
    """plan.md §4.3 / OQ-2 decision gate, applied at the bound we actually ship.

    The gate's literal trigger *did* fire at the design's proposed 500 nodes
    (14.1 s measured, see `benchmarks/c14_structure_diff.md`). The resolution was
    to tighten `MAX_TED_NODES` to the measured viable bound rather than add a JVM
    sidecar. This test guards that resolution: if a config change or a zss
    regression pushes the shipped bound over budget, it fails here rather than as
    a mystery timeout in production.
    """
    from app.diff.structure import _ted

    # The bound counts both sides of a segment pair.
    n = max(8, config.MAX_TED_NODES // 2)
    a = _synthetic_tree(n)
    b = _synthetic_tree(n)
    # Perturb b so the distance is non-trivial.
    if b.children:
        b.children[0].label = "heading3"

    timings = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ted(a, b)
        timings.append((time.perf_counter() - t0) * 1000.0)

    p95 = sorted(timings)[-1]
    assert p95 < config.TED_P95_BUDGET_MS, (
        f"zss p95 {p95:.1f} ms at {n} nodes/side exceeds the "
        f"{config.TED_P95_BUDGET_MS} ms budget at the shipped MAX_TED_NODES="
        f"{config.MAX_TED_NODES} -> lower the bound or escalate to APTED "
        "(plan.md §4.3 decision gate, OQ-2)"
    )
