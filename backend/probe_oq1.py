import pypdfium2 as pdfium
import pypdfium2.raw as raw
import ctypes

p = r"E:\Document_Comparison_Platform\real_world_corpus\statutes\17USC107_2018.pdf"
pdf = pdfium.PdfDocument(p)
page = pdf[0]
tp = page.get_textpage()
n = raw.FPDFText_CountChars(tp.raw)
print("chars on page 0:", n)

# Probe the font API on the first few non-space chars
found = 0
for i in range(min(n, 400)):
    ch = chr(raw.FPDFText_GetUnicode(tp.raw, i))
    if not ch.strip():
        continue
    size = raw.FPDFText_GetFontSize(tp.raw, i)
    buf = ctypes.create_string_buffer(128)
    flags = ctypes.c_int()
    ln = raw.FPDFText_GetFontInfo(tp.raw, i, buf, 128, ctypes.byref(flags))
    name = buf.raw[:max(ln-1,0)].decode("utf-8", "ignore")
    weight = raw.FPDFText_GetFontWeight(tp.raw, i)
    print(f"char={ch!r} size={size:.2f} font={name!r} flags={flags.value} weight={weight}")
    found += 1
    if found >= 5:
        break
