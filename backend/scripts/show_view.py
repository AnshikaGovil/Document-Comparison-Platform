"""Print the side-by-side view as text, to eyeball what the UI will render.

Verifies by inspection what `tests/test_render.py` verifies by assertion — and
prints the reconstruction check, because a viewer that loses characters is the
failure that matters most.

Run:  python scripts/show_view.py [--pair A B] [--changes-only] [--rows 40]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.diff.render import build_document_view  # noqa: E402
from app.parsers import parse  # noqa: E402
from app.pipeline import compare_documents  # noqa: E402

MARK = {
    "equal": "  ",
    "replace": "± ",
    "insert": "+ ",
    "delete": "- ",
    "move": "⇄ ",
    "format_only": "¶ ",
}


def render_side(segments, keep: tuple[str, ...], width: int) -> list[str]:
    """Wrap a side's segments, marking changed runs with [brackets]."""
    parts = []
    for seg in segments:
        if seg.kind not in keep:
            continue
        parts.append(seg.text if seg.kind == "equal" else f"[{seg.text}]")
    text = "".join(parts).replace("\n", " ")
    if not text:
        return [""]
    out, line = [], ""
    for word in text.split(" "):
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    out.append(line)
    return out or [""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--changes-only", action="store_true")
    ap.add_argument("--rows", type=int, default=40)
    args = ap.parse_args()

    rel_a, rel_b = args.pair or (
        "contracts/ca_gtc_2006-03.pdf",
        "contracts/ca_gtc_2007-03.pdf",
    )
    pa = Path(rel_a) if Path(rel_a).exists() else config.CORPUS_DIR / rel_a
    pb = Path(rel_b) if Path(rel_b).exists() else config.CORPUS_DIR / rel_b
    if not (pa.exists() and pb.exists()):
        print(f"missing {pa} or {pb}")
        return 1

    doc_a, doc_b = parse(pa), parse(pb)
    cs = compare_documents(pa, pb)
    view = build_document_view(doc_a, doc_b, cs.changes)

    term = shutil.get_terminal_size((160, 40)).columns
    col = max(30, (term - 9) // 2)

    print(f"{pa.name}  vs  {pb.name}")
    print(f"rows: {len(view.rows)}   changed: {len(view.changed_rows)}")
    print("=" * term)
    print(f"{'A':<{col}} | {'B'}")
    print("-" * term)

    shown = 0
    for row in view.rows:
        if args.changes_only and row.kind == "equal":
            continue
        left = render_side(row.a_segments, ("equal", "delete"), col)
        right = render_side(row.b_segments, ("equal", "insert"), col)
        for i in range(max(len(left), len(right))):
            mark = MARK[row.kind] if i == 0 else "  "
            l = left[i] if i < len(left) else ""
            r = right[i] if i < len(right) else ""
            print(f"{mark}{l:<{col}}| {r}")
        shown += 1
        if shown >= args.rows:
            print(f"... ({len(view.rows) - shown} more rows)")
            break

    # --- the guarantee ---------------------------------------------------
    print("=" * term)
    rebuilt_a = [
        "".join(s.text for s in r.a_segments if s.kind in ("equal", "delete"))
        for r in view.rows
        if r.a_block_id
    ]
    rebuilt_b = [
        "".join(s.text for s in r.b_segments if s.kind in ("equal", "insert"))
        for r in view.rows
        if r.b_block_id
    ]
    original_a = [
        (b.raw_text if b.raw_text is not None else b.text)
        for b in doc_a.text_blocks()
    ]
    original_b = [
        (b.raw_text if b.raw_text is not None else b.text)
        for b in doc_b.text_blocks()
    ]
    ok_a = rebuilt_a == original_a
    ok_b = rebuilt_b == original_b
    print(f"reconstruction A: {'OK' if ok_a else 'FAILED'}  "
          f"({sum(len(t) for t in original_a):,} chars)")
    print(f"reconstruction B: {'OK' if ok_b else 'FAILED'}  "
          f"({sum(len(t) for t in original_b):,} chars)")
    return 0 if (ok_a and ok_b) else 1


if __name__ == "__main__":
    raise SystemExit(main())
