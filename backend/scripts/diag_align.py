"""Diagnostic: what does C10 actually align on real cross-edition documents?

Written because `eval_embeddings.py` found only one reworded aligned pair across
three CA GTC edition gaps, which is not a plausible number for a document that
was genuinely revised over eleven years.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.diff.align import align_blocks  # noqa: E402
from app.parsers import parse  # noqa: E402

PAIRS = [
    ("contracts/ca_gtc_2005-10.pdf", "contracts/ca_gtc_2010-06.pdf"),
    ("contracts/ca_gtc_2010-06.pdf", "contracts/ca_gtc_2017-04.pdf"),
    ("statutes/17USC107_2018.pdf", "statutes/17USC107_2023.pdf"),
    ("regulations/21CFR11_2019.pdf", "regulations/21CFR11_2023.pdf"),
]


def main() -> int:
    for rel_a, rel_b in PAIRS:
        pa, pb = config.CORPUS_DIR / rel_a, config.CORPUS_DIR / rel_b
        if not (pa.exists() and pb.exists()):
            print(f"missing: {rel_a} or {rel_b}")
            continue
        doc_a, doc_b = parse(pa), parse(pb)
        ba, bb = doc_a.text_blocks(), doc_b.text_blocks()
        al = align_blocks(ba, bb)

        identical = reworded = 0
        for ai, bj in al.a_to_b.items():
            if ba[ai].text == bb[bj].text:
                identical += 1
            else:
                reworded += 1

        print(f"\n{rel_a}  ->  {rel_b}")
        print(f"  blocks: A={len(ba)} B={len(bb)}")
        print(f"  anchors={len(al.anchors)} matched={len(al.a_to_b)} "
              f"(identical={identical} reworded={reworded})")
        print(f"  unmatched: A={len(al.unmatched_a)} B={len(al.unmatched_b)}")
        med_a = sorted(len(b.text) for b in ba)[len(ba) // 2] if ba else 0
        print(f"  median block length A: {med_a} chars")
        for ai, bj in list(al.a_to_b.items())[:200]:
            if ba[ai].text != bb[bj].text:
                print(f"  e.g. A[{ai}]: {ba[ai].text[:110]!r}")
                print(f"       B[{bj}]: {bb[bj].text[:110]!r}")
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
