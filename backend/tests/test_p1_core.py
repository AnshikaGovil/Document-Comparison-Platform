"""P1 exit-criteria tests (plan.md section 5, Phase 1).

Includes the anchor-test suite from plan.md section 6.3, which is a
regression gate: these must always pass.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from app.detect import UnsupportedFormatError, detect_format
from app.diff.align import align_blocks, token_set_similarity
from app.diff.engine import diff_documents
from app.changeset import ChangeType
from app.ndm import SourceFormat
from app.normalize import (
    canonicalize_font,
    canonicalize_numbers,
    normalize_unicode,
    repair_hyphenation,
)
from app.parsers import parse
from app.pipeline import compare_documents
from app.tokenizer import tokenize


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def tmp_docs(tmp_path: Path):
    def _write(name: str, content: str) -> Path:
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        return p

    return _write


# ------------------------------------------------------------- C2 detector
class TestFormatDetection:
    def test_detects_txt(self, tmp_docs):
        p = tmp_docs("a.txt", "hello world")
        assert detect_format(p) == (SourceFormat.TXT, None)

    def test_detects_markdown(self, tmp_docs):
        p = tmp_docs("a.md", "# Title\n\nBody.")
        assert detect_format(p) == (SourceFormat.MD, None)

    def test_detects_code_by_extension(self, tmp_docs):
        p = tmp_docs("a.py", "def f():\n    return 1\n")
        assert detect_format(p) == (SourceFormat.CODE, "python")

    def test_detection_is_content_based_not_extension_based(self, tmp_path):
        """A PDF renamed to .txt must still be detected as a PDF."""
        p = tmp_path / "actually_a_pdf.txt"
        p.write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        assert detect_format(p)[0] == SourceFormat.PDF

    def test_renamed_zip_fails_cleanly(self, tmp_path):
        p = tmp_path / "fake.docx"
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("hello.txt", "not a document")
        with pytest.raises(UnsupportedFormatError):
            detect_format(p)

    def test_legacy_doc_gives_actionable_error(self, tmp_path):
        p = tmp_path / "old.doc"
        p.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
        with pytest.raises(UnsupportedFormatError, match="convert to .docx"):
            detect_format(p)


# ------------------------------------------------------------ C8 normalizer
class TestNormalization:
    def test_font_canonicalization_strips_subset_prefix(self):
        assert canonicalize_font("ABCDEF+TimesNewRoman-BoldMT") == "serif-times"

    def test_font_canonicalization_discards_pdf_object_ids(self):
        """The measured failure mode: 128 formatting changes whose entire
        content was a PDF object number."""
        assert canonicalize_font("Type3 (1767 0 R)") == canonicalize_font(
            "Type3 (1847 0 R)"
        )

    def test_font_canonicalization_unifies_equivalent_families(self):
        assert canonicalize_font("Arial") == canonicalize_font("Helvetica")
        assert canonicalize_font("LiberationSerif") == canonicalize_font("Times")

    def test_hyphenation_repair(self):
        text = "the inter-\nnational agreement"
        out, joins = repair_hyphenation(text)
        assert out == "the international agreement"
        assert joins == 1

    def test_hyphenation_repair_preserves_real_compounds(self):
        text = "a cost-effective solution"
        out, joins = repair_hyphenation(text)
        assert out == text
        assert joins == 0

    def test_ligature_expansion(self):
        assert normalize_unicode("deﬁne") == "define"

    def test_smart_quote_folding(self):
        assert normalize_unicode("“hello”") == '"hello"'

    def test_number_canonicalization(self):
        assert canonicalize_numbers("within thirty (30) days") == "within 30 days"


# ------------------------------------------------------------- C9 tokenizer
class TestTokenizer:
    def test_keeps_section_references_whole(self):
        toks = [t.text for t in tokenize("See Section 3.2(a) below")]
        assert "Section 3.2(a)" in toks

    def test_keeps_money_whole(self):
        toks = [t.text for t in tokenize("pay USD 1,000,000 now")]
        assert "USD 1,000,000" in toks

    def test_keeps_durations_whole(self):
        toks = [t.text for t in tokenize("within 30 days of")]
        assert "30 days" in toks

    def test_offsets_are_valid(self):
        text = "Hello, world!"
        for t in tokenize(text):
            assert text[t.start : t.end] == t.text


# --------------------------------------------------------------- C10 aligner
class TestAlignment:
    def test_identical_documents_align_fully(self, tmp_docs):
        content = "Alpha paragraph here.\n\nBeta paragraph here.\n\nGamma one."
        a = parse(tmp_docs("a.txt", content))
        b = parse(tmp_docs("b.txt", content))
        al = align_blocks(a.text_blocks(), b.text_blocks())
        assert len(al.a_to_b) == 3
        assert not al.unmatched_a and not al.unmatched_b

    def test_similarity_bounds(self):
        assert token_set_similarity([], []) == 1.0
        assert token_set_similarity(["a"], []) == 0.0
        assert token_set_similarity(["a", "b"], ["a", "b"]) == 1.0


# -------------------------------------------------- C11/C12/C13 diff engine
class TestDiffEngine:
    def test_identical_documents_produce_zero_changes(self, tmp_docs):
        """Hard gate - any change reported between a document and itself is
        a defect, not a metric."""
        content = "One paragraph.\n\nTwo paragraph.\n\nThree paragraph."
        cs = compare_documents(
            tmp_docs("a.txt", content), tmp_docs("b.txt", content)
        )
        assert cs.stats["total"] == 0
        assert cs.similarity.overall == 1.0

    def test_pure_insertion(self, tmp_docs):
        a = tmp_docs("a.txt", "First para.\n\nSecond para.")
        b = tmp_docs("b.txt", "First para.\n\nInserted para.\n\nSecond para.")
        cs = compare_documents(a, b)
        types = [c.type for c in cs.changes]
        assert ChangeType.INSERT in types
        assert cs.stats["by_type"].get("insert") == 1

    def test_pure_deletion(self, tmp_docs):
        a = tmp_docs("a.txt", "First para.\n\nDoomed para.\n\nSecond para.")
        b = tmp_docs("b.txt", "First para.\n\nSecond para.")
        cs = compare_documents(a, b)
        assert cs.stats["by_type"].get("delete") == 1

    def test_replacement_within_block(self, tmp_docs):
        a = tmp_docs("a.txt", "Supplier shall deliver within 30 days of order.")
        b = tmp_docs("b.txt", "Supplier shall deliver within 45 days of order.")
        cs = compare_documents(a, b)
        assert cs.stats["by_type"].get("replace") == 1
        change = cs.changes[0]
        assert change.signals.numeric_changed is True
        assert 30.0 in change.signals.numbers_before
        assert 45.0 in change.signals.numbers_after

    def test_move_detection(self, tmp_docs):
        """Draftable's headline capability: relocated text is a move, not a
        delete plus an insert."""
        para_a = "Alpha section discusses the initial terms and conditions."
        para_b = "Beta section covers payment schedules in full detail."
        para_c = "Gamma section addresses termination rights and remedies."
        para_d = "Delta section lists the governing law and jurisdiction."
        para_e = "Epsilon section enumerates the notice requirements herein."

        a = tmp_docs("a.txt", "\n\n".join([para_a, para_b, para_c, para_d, para_e]))
        b = tmp_docs("b.txt", "\n\n".join([para_b, para_c, para_d, para_e, para_a]))
        cs = compare_documents(a, b)
        move_types = {ChangeType.MOVE, ChangeType.MOVE_WITH_EDIT}
        assert any(c.type in move_types for c in cs.changes), (
            f"expected a move, got {[c.type.value for c in cs.changes]}"
        )

    def test_hyphenation_reflow_produces_no_content_change(self, tmp_docs):
        """A reflowed document with line-broken words must report 0 changes."""
        a = tmp_docs("a.txt", "The inter-\nnational agree-\nment is bind-\ning here.")
        b = tmp_docs("b.txt", "The international agreement is binding here.")
        cs = compare_documents(a, b)
        assert cs.stats["total"] == 0, f"got {[c.type.value for c in cs.changes]}"


# ------------------------------------------------------ anchor tests (6.3)
class TestAnchors:
    def test_identical_files_score_exactly_one(self, tmp_docs):
        content = "Anchor test content.\n\nSecond block of content."
        cs = compare_documents(
            tmp_docs("a.txt", content), tmp_docs("b.txt", content)
        )
        assert cs.similarity.overall == 1.0

    def test_whitespace_only_change(self, tmp_docs):
        a = tmp_docs("a.txt", "Hello   world  with spacing.")
        b = tmp_docs("b.txt", "Hello world with spacing.")
        cs = compare_documents(a, b)
        assert cs.similarity.overall > 0.995

    def test_section_reorder_stays_high(self, tmp_docs):
        paras = [
            f"Section {i} contains substantive contractual text for testing."
            for i in range(1, 7)
        ]
        a = tmp_docs("a.txt", "\n\n".join(paras))
        b = tmp_docs("b.txt", "\n\n".join(paras[3:] + paras[:3]))
        cs = compare_documents(a, b)
        assert cs.similarity.overall > 0.92, (
            f"reorder scored {cs.similarity.overall}; moves must be cheap"
        )

    def test_gut_and_replace_scores_near_zero(self, tmp_docs):
        a = tmp_docs("a.txt", "Short original bill text about fisheries policy.")
        b = tmp_docs(
            "b.txt",
            "\n\n".join(
                f"Completely different enacted provision number {i} covering "
                f"unrelated appropriations and defense authorizations."
                for i in range(40)
            ),
        )
        cs = compare_documents(a, b)
        assert cs.similarity.overall < 0.05, (
            f"gut-and-replace scored {cs.similarity.overall}; must not flatter"
        )

    def test_monotonicity(self, tmp_docs):
        base = [f"Paragraph {i} with original content here." for i in range(10)]
        a = tmp_docs("a.txt", "\n\n".join(base))
        scores = []
        for n in (1, 3, 5, 7):
            mutated = list(base)
            for i in range(n):
                mutated[i] = f"Paragraph {i} with entirely rewritten wording."
            b = tmp_docs(f"b{n}.txt", "\n\n".join(mutated))
            scores.append(compare_documents(a, b).similarity.overall)
        assert scores == sorted(scores, reverse=True), (
            f"similarity not monotonic under cumulative change: {scores}"
        )

    def test_empty_document_handled(self, tmp_docs):
        a = tmp_docs("a.txt", "")
        b = tmp_docs("b.txt", "Now there is content.")
        cs = compare_documents(a, b)
        assert cs.stats["total"] >= 1
        assert 0.0 <= cs.similarity.overall <= 1.0


# ------------------------------------------------------------ C21 metadata
class TestMetadata:
    def test_line_ending_change_is_detected(self, tmp_path):
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_bytes(b"line one\r\nline two")
        b.write_bytes(b"line one\nline two")
        cs = compare_documents(a, b)
        fields = {m.field for m in cs.metadata_diff}
        assert "line_ending_style" in fields

    def test_metadata_is_separate_from_content_changes(self, tmp_path):
        a = tmp_path / "a.txt"
        b = tmp_path / "renamed.txt"
        a.write_bytes(b"identical content here")
        b.write_bytes(b"identical content here")
        cs = compare_documents(a, b)
        assert cs.stats["total"] == 0          # no content changes
        assert any(m.field == "filename" for m in cs.metadata_diff)


# ------------------------------------------------------------- C22 scoring
class TestSimilarity:
    def test_components_are_reported_not_just_composite(self, tmp_docs):
        a = tmp_docs("a.txt", "Some content for scoring.")
        b = tmp_docs("b.txt", "Some altered content for scoring.")
        cs = compare_documents(a, b)
        assert cs.similarity.components.textual is not None
        assert cs.similarity.weights
        assert cs.similarity.interpretation

    def test_semantic_component_absent_in_p1(self, tmp_docs):
        """An absent E must have its weight redistributed, not zeroed.

        The two documents have to be genuinely unrelated. E is scored per
        *aligned pair*, so any fixture whose two sides align produces a semantic
        score wherever an embedding model is configured, and then this asserts
        nothing. The original fixture was `Content here.` / `Content there.`,
        which stopped aligning-free once short blocks gained a character-level
        similarity fallback (C10c) — two near-identical lines now pair as a
        replace, which is correct, and left this testing the wrong thing.
        """
        a = tmp_docs("a.txt", "Alpha bravo charlie delta.")
        b = tmp_docs("b.txt", "Xigma yankee zulu omicron.")
        cs = compare_documents(a, b)
        assert cs.similarity.components.semantic is None
        assert "semantic" not in cs.similarity.weights
        assert abs(sum(cs.similarity.weights.values()) - 1.0) < 1e-6
