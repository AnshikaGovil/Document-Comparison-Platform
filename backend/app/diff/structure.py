"""C14 — anchored tree edit distance (`design_document.md` §4.2.3).

APTED is exact and O(n^3). A 500-page DOCX has ~50,000 nodes, and 50,000^3 is
not a number we can spend. The fix is to **never run it globally**:

1. Anchor the two trees using the Tier-1 block anchors from ``align.py``.
2. Decompose into corresponding subtree pairs between consecutive anchors.
3. Bound each pair at ``MAX_TED_NODES``; if still over, fall back to a greedy
   label match and set ``structure_diff_degraded`` on that region.
4. Run TED on each bounded pair independently.
5. Merge the per-subtree edit scripts, translating node indices back to block ids.

`plan.md` §4.3 picks **zss** (pure-Python Zhang-Shasha, MIT) over APTED for P2 on
sequencing grounds, not purity: the anchoring already bounds subtrees to <=500
nodes, so zss's worse asymptotics may be irrelevant in absolute terms. That is a
claim to *measure*, so ``scripts/bench_ted.py`` records p50/p95 at 100/250/500
nodes against the ``TED_P95_BUDGET_MS`` gate. Adding a JVM sidecar on day one to
solve a problem we have not confirmed exists is premature.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .. import config
from ..ndm import NDM, Block, BlockType


# --------------------------------------------------------------------------
# Tree construction
# --------------------------------------------------------------------------
@dataclass
class TreeNode:
    """A node in the document structure tree.

    ``label`` is what TED compares. It is deliberately *structural* — block type
    plus heading level — and never the block's prose. Prose differences are the
    text diff's job (C11); conflating the two double-counts every edit.
    """

    block_id: str
    label: str
    text: str = ""
    children: list["TreeNode"] = field(default_factory=list)

    # zss node interface -------------------------------------------------
    @staticmethod
    def get_children(node: "TreeNode") -> list["TreeNode"]:
        return node.children

    @staticmethod
    def get_label(node: "TreeNode") -> str:
        return node.label

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def is_leaf(self) -> bool:
        return not self.children


def _label_for(block: Block) -> str:
    if block.type == BlockType.HEADING:
        return f"heading{block.level or 1}"
    if block.type == BlockType.LIST_ITEM:
        return f"list_item{block.level or 1}"
    return block.type.value


def build_structure_tree(doc: NDM) -> TreeNode:
    """Derive the nested tree from ``parent_id`` edges.

    Parsers that do not model hierarchy (TXT) yield a flat tree of depth 1,
    which is correct: for formats without meaningful structure the R component
    is undefined and its weight is redistributed (§4.7.1).
    """
    nodes: dict[str, TreeNode] = {}
    for b in sorted(doc.blocks, key=lambda x: x.order):
        if b.type == BlockType.PAGE_BREAK:
            continue
        nodes[b.block_id] = TreeNode(
            block_id=b.block_id, label=_label_for(b), text=b.text
        )

    root = TreeNode(block_id="__root__", label="document")
    for b in sorted(doc.blocks, key=lambda x: x.order):
        node = nodes.get(b.block_id)
        if node is None:
            continue
        parent = nodes.get(b.parent_id) if b.parent_id else None
        (parent or root).children.append(node)
    return root


# --------------------------------------------------------------------------
# Cost model (§4.2.3)
# --------------------------------------------------------------------------
def _insert_cost(node: TreeNode) -> float:
    return config.TED_COST_LEAF if node.is_leaf() else config.TED_COST_INTERNAL


def _remove_cost(node: TreeNode) -> float:
    return _insert_cost(node)


def _update_cost(a: TreeNode, b: TreeNode) -> float:
    if a.label == b.label:
        return 0.0
    return config.TED_COST_RENAME


# --------------------------------------------------------------------------
# Anchored decomposition
# --------------------------------------------------------------------------
def _flatten_top_level(root: TreeNode) -> list[TreeNode]:
    return list(root.children)


def _segment_by_anchor(
    a_nodes: list[TreeNode],
    b_nodes: list[TreeNode],
) -> list[tuple[list[TreeNode], list[TreeNode]]]:
    """Split two top-level node sequences into corresponding runs, pinned by
    nodes whose (label, text) is identical and unique on both sides."""
    def index(nodes: list[TreeNode]) -> dict[tuple[str, str], list[int]]:
        out: dict[tuple[str, str], list[int]] = {}
        for i, n in enumerate(nodes):
            if len(n.text) >= 12:
                out.setdefault((n.label, n.text), []).append(i)
        return out

    ia, ib = index(a_nodes), index(b_nodes)
    anchors = sorted(
        (ia[k][0], ib[k][0])
        for k in ia.keys() & ib.keys()
        if len(ia[k]) == 1 and len(ib[k]) == 1
    )

    # Keep a strictly increasing subsequence so segments never cross.
    kept: list[tuple[int, int]] = []
    last_b = -1
    for ai, bi in anchors:
        if bi > last_b:
            kept.append((ai, bi))
            last_b = bi

    segments: list[tuple[list[TreeNode], list[TreeNode]]] = []
    prev_a = prev_b = 0
    for ai, bi in kept:
        if ai > prev_a or bi > prev_b:
            segments.append((a_nodes[prev_a:ai], b_nodes[prev_b:bi]))
        # The anchor pair itself still needs its *subtrees* compared.
        segments.append(([a_nodes[ai]], [b_nodes[bi]]))
        prev_a, prev_b = ai + 1, bi + 1
    if prev_a < len(a_nodes) or prev_b < len(b_nodes):
        segments.append((a_nodes[prev_a:], b_nodes[prev_b:]))
    return segments or [(a_nodes, b_nodes)]


def _greedy_label_distance(a: list[TreeNode], b: list[TreeNode]) -> float:
    """Degraded fallback when a segment blows the node bound.

    Multiset difference over labels. Approximate and *says so* — the caller sets
    ``structure_diff_degraded``. Degrading loudly beats timing out silently.
    """
    from collections import Counter

    ca = Counter(n.label for na in a for n in na.walk())
    cb = Counter(n.label for nb in b for n in nb.walk())
    return float(sum((ca - cb).values()) + sum((cb - ca).values()))


@dataclass
class StructureDiffResult:
    distance: float
    nodes_a: int
    nodes_b: int
    degraded: bool = False
    segments_run: int = 0
    segments_degraded: int = 0
    elapsed_ms: float = 0.0
    changes: list[dict] = field(default_factory=list)

    def normalized_similarity(self) -> float | None:
        """R = 1 - TED / max(|nodes_A|, |nodes_B|)  (§4.7.1 component R)."""
        denom = max(self.nodes_a, self.nodes_b)
        if denom == 0:
            return None
        return max(0.0, 1.0 - self.distance / denom)


def _ted(a: TreeNode, b: TreeNode) -> float:
    from zss import distance

    return float(
        distance(
            a,
            b,
            get_children=TreeNode.get_children,
            insert_cost=_insert_cost,
            remove_cost=_remove_cost,
            update_cost=_update_cost,
        )
    )


def _wrap(nodes: list[TreeNode]) -> TreeNode:
    return TreeNode(block_id="__seg__", label="segment", children=list(nodes))


def structure_diff(doc_a: NDM, doc_b: NDM) -> StructureDiffResult:
    t0 = time.perf_counter()
    root_a = build_structure_tree(doc_a)
    root_b = build_structure_tree(doc_b)

    nodes_a = root_a.size() - 1  # exclude the synthetic root
    nodes_b = root_b.size() - 1

    segments = _segment_by_anchor(_flatten_top_level(root_a), _flatten_top_level(root_b))

    total = 0.0
    degraded_segments = 0
    run_segments = 0
    changes: list[dict] = []

    for seg_a, seg_b in segments:
        if not seg_a and not seg_b:
            continue
        size = sum(n.size() for n in seg_a) + sum(n.size() for n in seg_b)

        if size > config.MAX_TED_NODES:
            total += _greedy_label_distance(seg_a, seg_b)
            degraded_segments += 1
            continue

        wa, wb = _wrap(seg_a), _wrap(seg_b)
        total += _ted(wa, wb)
        run_segments += 1

        # Surface label-level structural edits (heading level changes and
        # nesting moves) as changes the UI can show in an outline view.
        la = [(n.block_id, n.label) for n in wa.walk() if n.label != "segment"]
        lb = [(n.block_id, n.label) for n in wb.walk() if n.label != "segment"]
        for (bid_a, lab_a), (bid_b, lab_b) in zip(la, lb):
            if lab_a != lab_b:
                changes.append(
                    {
                        "block_id_a": bid_a,
                        "block_id_b": bid_b,
                        "label_a": lab_a,
                        "label_b": lab_b,
                    }
                )

    return StructureDiffResult(
        distance=total,
        nodes_a=nodes_a,
        nodes_b=nodes_b,
        degraded=degraded_segments > 0,
        segments_run=run_segments,
        segments_degraded=degraded_segments,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        changes=changes,
    )
