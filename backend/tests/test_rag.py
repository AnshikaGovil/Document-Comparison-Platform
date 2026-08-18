"""C23 — hybrid policy retrieval.

The hardest requirement in §4.5.3 is not retrieval quality, it is the cold
start: "The system must be *useful* with zero policy corpus and *better* with
one. This is a hard requirement — a design that only works after a customer
uploads a playbook will never get adopted." So that is tested first.
"""

from __future__ import annotations

import pytest

from app.ai.rag import (
    Bm25Index,
    PolicyRetriever,
    chunk_policy_text,
    load_corpus,
    reciprocal_rank_fusion,
    tokenize,
)
from app.changeset import Change, ChangeType, Side

PLAYBOOK = """# Liability

## Limitation of Liability
Aggregate liability should be capped at twelve months of fees paid under the
agreement. Caps below that threshold require approval from Legal. Uncapped
indemnities must be escalated without exception.

## Indemnification
The supplier should indemnify the buyer for third party intellectual property
claims. Mutual indemnities are acceptable where the risk is genuinely shared.

# Commercial

## Payment Terms
Standard payment terms are net thirty days. Terms beyond net sixty days create a
working capital problem and require Finance sign-off.

## Delivery
Firm delivery dates are preferred. Commercially reasonable efforts language
weakens the obligation and should be resisted for critical path items.

# Governance

## Governing Law
Delaware or New York law is preferred for US counterparties. Foreign governing
law requires review of enforceability and dispute cost.
"""


def _change(before: str, after: str, section=None) -> Change:
    return Change(
        change_id="chg_0001",
        type=ChangeType.REPLACE,
        before=Side(text=before),
        after=Side(text=after),
        section_path=section or [],
    )


# --------------------------------------------------------------------------
# Cold start — the hard requirement
# --------------------------------------------------------------------------


def test_empty_corpus_retrieves_nothing_and_does_not_raise():
    r = PolicyRetriever([])
    assert r.is_empty
    assert r.retrieve("indemnification cap") == []
    assert r.retrieve_for_changes([_change("a", "b")]) == []


def test_missing_corpus_directory_yields_an_empty_retriever(tmp_path):
    r = load_corpus(tmp_path / "does-not-exist")
    assert r.is_empty


def test_report_generation_works_with_no_policy_corpus(tmp_path, monkeypatch):
    """The whole pipeline must run at zero corpus. A prompt that claims a
    playbook was consulted when none was is worse than one that says none was."""
    from app.ai.prompts import render_change_batch

    rendered = render_change_batch(
        [{"change_id": "chg_0001", "type": "replace",
          "before_text": "x", "after_text": "y", "signals": {}}],
        policy_chunks=None,
    )
    assert "none loaded" in rendered.lower()
    assert "do not cite policy_refs" in rendered.lower()


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def test_chunking_preserves_the_heading_path():
    chunks = chunk_policy_text(PLAYBOOK, source="playbook.md")
    assert chunks
    paths = [tuple(c.heading_path) for c in chunks]
    assert ("Liability", "Limitation of Liability") in paths
    assert ("Governance", "Governing Law") in paths


def test_chunk_ref_ids_are_stable_across_runs():
    """A citation must stay valid between generations."""
    a = chunk_policy_text(PLAYBOOK, source="playbook.md")
    b = chunk_policy_text(PLAYBOOK, source="playbook.md")
    assert [c.policy_ref_id for c in a] == [c.policy_ref_id for c in b]


def test_chunks_carry_detected_clause_types():
    chunks = chunk_policy_text(PLAYBOOK, source="playbook.md")
    types = {t for c in chunks for t in c.clause_types}
    assert "limitation_of_liability" in types
    assert "payment" in types


# --------------------------------------------------------------------------
# BM25 — the reason retrieval is hybrid
# --------------------------------------------------------------------------


def test_bm25_finds_the_exact_legal_term():
    """Exact term matches carry heavy signal in legal text — the specific thing
    dense retrieval smears."""
    chunks = chunk_policy_text(PLAYBOOK, source="p.md")
    index = Bm25Index(chunks)
    hits = index.search("indemnification", top_k=3)
    assert hits
    top = chunks[hits[0][0]]
    assert "indemnif" in top.text.lower() or "Indemnification" in top.heading_path


def test_bm25_returns_nothing_for_an_unrelated_query():
    index = Bm25Index(chunk_policy_text(PLAYBOOK, source="p.md"))
    assert index.search("photosynthesis chlorophyll", top_k=3) == []


def test_stopwords_do_not_dominate_legal_text():
    """"shall" and "party" appear in every clause; if they scored, every query
    would match everything."""
    toks = tokenize("The party shall be liable pursuant to this Agreement")
    assert "shall" not in toks and "party" not in toks
    assert "liable" in toks


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------


def test_rrf_rewards_documents_ranked_well_by_both_retrievers():
    lexical = [3, 1, 2]
    dense = [1, 3, 4]
    fused = reciprocal_rank_fusion([lexical, dense])
    assert fused[0][0] in {1, 3}
    ids = [doc for doc, _ in fused]
    assert 4 in ids and 2 in ids


def test_rrf_needs_no_score_calibration():
    """Rank-based by design: BM25 scores and cosines live on incomparable
    scales, and normalising them into agreement has no principled stop."""
    fused_a = reciprocal_rank_fusion([[5, 6], [6, 5]])
    fused_b = reciprocal_rank_fusion([[5, 6], [6, 5]])
    assert fused_a == fused_b


# --------------------------------------------------------------------------
# Query construction and end-to-end retrieval
# --------------------------------------------------------------------------


def test_query_is_built_from_structure_not_raw_text():
    """§4.5.3: raw changed text is noisy. A 30 -> 45 edit must not retrieve
    playbook entries about numbers."""
    change = _change(
        "Supplier shall deliver within thirty (30) days.",
        "Supplier shall deliver within forty-five (45) days.",
        section=["4. Delivery", "4.2 Delivery Window"],
    )
    query = PolicyRetriever.build_query(change)
    assert "Delivery" in query
    assert "thirty" not in query.lower()


def test_retrieval_returns_the_relevant_playbook_section():
    retriever = PolicyRetriever(chunk_policy_text(PLAYBOOK, source="p.md"))
    change = _change(
        "Aggregate liability shall not exceed the fees paid.",
        "Aggregate liability shall not exceed $10,000.",
        section=["8. Limitation of Liability"],
    )
    hits = retriever.retrieve(PolicyRetriever.build_query(change), top_k=3)
    assert hits
    joined = " ".join(h.text.lower() + " " + " ".join(h.heading_path).lower()
                      for h in hits)
    assert "liability" in joined


def test_retrieve_for_changes_deduplicates_by_ref_id():
    retriever = PolicyRetriever(chunk_policy_text(PLAYBOOK, source="p.md"))
    change = _change(
        "Aggregate liability shall not exceed the fees paid.",
        "Aggregate liability shall not exceed $10,000.",
        section=["8. Limitation of Liability"],
    )
    chunks = retriever.retrieve_for_changes([change, change, change])
    ids = [c["policy_ref_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_loaded_corpus_is_searchable(tmp_path):
    (tmp_path / "playbook.md").write_text(PLAYBOOK, encoding="utf-8")
    retriever = load_corpus(tmp_path)
    assert not retriever.is_empty
    assert retriever.retrieve("payment terms net sixty", top_k=2)


def test_retrieved_chunks_render_with_citable_ids():
    from app.ai.prompts import render_change_batch

    retriever = PolicyRetriever(chunk_policy_text(PLAYBOOK, source="p.md"))
    chunks = retriever.retrieve_for_changes([
        _change("liability capped at fees", "liability uncapped",
                section=["Limitation of Liability"])
    ])
    assert chunks
    rendered = render_change_batch(
        [{"change_id": "chg_0001", "type": "replace",
          "before_text": "x", "after_text": "y", "signals": {}}],
        policy_chunks=chunks,
    )
    assert chunks[0]["policy_ref_id"] in rendered
    assert "cite policy_ref_id" in rendered
