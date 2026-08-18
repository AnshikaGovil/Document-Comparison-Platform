import time, sys
from app.parsers import parse
from app.parsers.pdf import ScannedDocumentError

C = r"E:\Document_Comparison_Platform\real_world_corpus"
cases = [
    ("statutes/17USC107_2018.pdf", "cross-producer statute"),
    ("regulations/21CFR11_2019.pdf", "two-column CFR"),
    ("scanned/patriot_act_A_native.pdf", "born-digital"),
    ("scanned/patriot_act_B_scanned.pdf", "scanned+OCR layer"),
    ("scanned/ia_congressional_report_scan.pdf", "MRC scan, text-free pages"),
    ("tax_forms/f1040_2022.pdf", "XFA form"),
]
for rel, label in cases:
    t = time.time()
    try:
        d = parse(rf"{C}\{rel}")
        cols = sorted({b.geometry.column for b in d.blocks if b.geometry})
        fonts = sorted({b.style.font_family_canonical for b in d.blocks})[:4]
        print(f"OK   {label:28} pages={d.metadata.page_count:>4} blocks={len(d.blocks):>5} "
              f"cols={cols} {time.time()-t:.1f}s")
        print(f"     classes={dict((c, d.metadata.extra['page_classes'].count(c)) for c in set(d.metadata.extra['page_classes']))} fonts={fonts}")
        if d.warnings: print(f"     WARN: {d.warnings[0][:100]}")
    except ScannedDocumentError as e:
        print(f"GATE {label:28} REJECTED: {str(e)[:95]}")
    except Exception as e:
        print(f"FAIL {label:28} {type(e).__name__}: {str(e)[:80]}")
