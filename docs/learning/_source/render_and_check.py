"""Render the guide with installed Microsoft Word, then inspect its pages.

Uses a separate hidden Word instance and closes only the document it opens.
Requires pywin32 and PyMuPDF; rendering is optional for using the DOCX.
"""
from pathlib import Path
import json
import re

import fitz
from PIL import Image, ImageDraw
import win32com.client

ROOT = Path(__file__).resolve().parent.parent
DOCX = ROOT / "Infen-Inference-Engineering-Foundations.docx"
PDF = DOCX.with_suffix(".pdf")
QA = ROOT / "_source" / "quality-check"
QA.mkdir(parents=True, exist_ok=True)

word = win32com.client.DispatchEx("Word.Application")
opened = None
try:
    word.Visible = False
    word.DisplayAlerts = 0
    word.AutomationSecurity = 3
    opened = word.Documents.Open(str(DOCX), ReadOnly=False, AddToRecentFiles=False)
    opened.Fields.Update()
    for section in opened.Sections:
        for footer in section.Footers:
            footer.Range.Fields.Update()
    opened.Repaginate()
    print("Word page count:", opened.ComputeStatistics(2))
    opened.Save()
    opened.ExportAsFixedFormat(str(PDF), 17)
finally:
    if opened is not None:
        opened.Close(False)
    word.Quit()

pdf = fitz.open(PDF)
pages = []
for i, pg in enumerate(pdf):
    text = pg.get_text()
    words = len(re.findall(r"\S+", text))
    lines = text.splitlines()
    heading = next((s.strip() for s in lines if re.match(r"^\d{2}\s", s.strip())), "Cover or overflow")
    pages.append({"page": i + 1, "words": words, "images": len(pg.get_images()), "heading": heading})
    pix = pg.get_pixmap(matrix=fitz.Matrix(0.65, 0.65), alpha=False)
    pix.save(QA / f"page-{i + 1:02d}.png")

for first in range(0, len(pdf), 8):
    thumbs = []
    for index in range(first, min(first + 8, len(pdf))):
        im = Image.open(QA / f"page-{index + 1:02d}.png").convert("RGB")
        im.thumbnail((290, 425))
        thumbs.append((index + 1, im))
    sheet = Image.new("RGB", (4 * 310, 2 * 465), "#DDE4EB")
    draw = ImageDraw.Draw(sheet)
    for slot, (number, im) in enumerate(thumbs):
        x, y = (slot % 4) * 310 + 10, (slot // 4) * 465 + 25
        sheet.paste(im, (x, y))
        draw.text((x, y - 17), f"Page {number}", fill="#17324D")
    sheet.save(QA / f"contact-{first // 8 + 1}.png")

all_text = "\n".join(pg.get_text() for pg in pdf)
checks = {
    "page_count": len(pdf),
    "within_requested_limit": len(pdf) <= 45,
    "has_32_numbered_sections_including_cover": all(re.search(rf"\b{n:02d}\s", all_text) for n in range(2, 33)),
    "short_overflow_pages": [p["page"] for p in pages if p["words"] < 55],
    "pages": pages,
}
(QA / "report.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
(QA / "rendered-text.txt").write_text(all_text, encoding="utf-8")
print(json.dumps(checks, indent=2))
if not checks["within_requested_limit"]:
    raise SystemExit("Document exceeded 45 pages")
print("Rendered PDF:", PDF)
