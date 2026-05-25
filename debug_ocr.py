"""
debug_ocr.py — Run this ONCE on your machine to see exactly what
PaddleOCR returns for Raghu_aadhar.pdf.

Usage:
    python debug_ocr.py Raghu_aadhar.pdf

Output: prints every OCR token with its Y-centre and confidence.
Send this output and we can fix the tolerance precisely.
"""
import sys, re, fitz, cv2, numpy as np
import ocr_engine as _ocr
import aadhaar_patterns as ap

pdf_path = sys.argv[1] if len(sys.argv) > 1 else "Raghu_aadhar.pdf"
print(f"Processing: {pdf_path}")

with open(pdf_path, "rb") as f:
    pdf_bytes = f.read()

doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
page = doc[0]
png  = _ocr.render_page(page)
doc.close()

print(f"Rendered: {len(png)//1024} KB")
words = _ocr.run_ocr(png)
print(f"Total OCR words: {len(words)}\n")

print("=== ALL TOKENS (sorted by Y) ===")
def yc(w):
    poly = w.get("polygon", [])
    ys = [pt[1] for pt in poly]
    return (min(ys)+max(ys))/2 if ys else 0

words_sorted = sorted(words, key=yc)
for w in words_sorted:
    y  = yc(w)
    h  = ap._word_height(w)
    d  = re.sub(r'\D','',w['text'])
    marker = " <<<< 4-DIGIT" if len(d)==4 else ""
    print(f"  y={y:7.1f}  h={h:5.1f}  conf={w['conf']:.2f}  text={w['text']!r:20s}{marker}")

print("\n=== 4-DIGIT TOKENS ONLY ===")
four_digit = [(yc(w), w) for w in words if len(re.sub(r'\D','',w['text']))==4]
four_digit.sort()
for y, w in four_digit:
    d = re.sub(r'\D','',w['text'])
    h = ap._word_height(w)
    print(f"  y={y:7.1f}  h={h:5.1f}  digits={d}  text={w['text']!r}")

print("\n=== Y-GAPS BETWEEN CONSECUTIVE 4-DIGIT TOKENS ===")
for i in range(1, len(four_digit)):
    y1, w1 = four_digit[i-1]
    y2, w2 = four_digit[i]
    d1 = re.sub(r'\D','',w1['text'])
    d2 = re.sub(r'\D','',w2['text'])
    tol_strict = max(8.0, 0.25 * ap._word_height(w1))
    tol_loose  = max(20.0, 0.6  * ap._word_height(w1))
    same_strict = abs(y2-y1) <= tol_strict
    same_loose  = abs(y2-y1) <= tol_loose
    print(f"  {d1}(y={y1:.0f}) → {d2}(y={y2:.0f})  gap={abs(y2-y1):.0f}px  "
          f"strict={same_strict}  loose={same_loose}")

print("\n=== DETECTION RESULT ===")
full_text = _ocr.words_to_text(words)
seen = set()
hits = ap.detect_aadhaar_on_page(words, full_text, 1, seen=seen)
for h in hits:
    print(f"  status={h.status}  digits={h.digits}  source={h.source}")
if not hits:
    print("  (no hits)")
