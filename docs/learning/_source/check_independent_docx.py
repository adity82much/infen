"""Check DOCX pagination using Word; no PDF deliverable or PDF export.

Word exports a temporary XPS only for internal raster/text layout inspection.
Requires python-docx, Pillow, PyMuPDF and pywin32 plus Microsoft Word.
"""
from pathlib import Path
from zipfile import ZipFile
import json
import re
import xml.etree.ElementTree as ET

import pymupdf
from PIL import Image, ImageDraw
import win32com.client

ROOT = Path(__file__).resolve().parent.parent
DOCX = ROOT / 'Infen-Inference-Engineering-Foundations.docx'
QA = ROOT / '_source' / 'quality-check-independent'
QA.mkdir(exist_ok=True)
XPS = Path('C:/Users/ADIDU/AppData/Local/Temp/opencode/infen-independent-layout.xps')
expected = (ROOT / '_source' / 'independent-expected-sections.txt').read_text(encoding='utf-8').splitlines()

word = win32com.client.DispatchEx('Word.Application')
opened = None
word_pages = []
try:
    word.Visible = False
    word.DisplayAlerts = 0
    word.AutomationSecurity = 3
    opened = word.Documents.Open(str(DOCX), ReadOnly=False, AddToRecentFiles=False)
    opened.Repaginate()
    opened.Fields.Update()
    for section in opened.Sections:
        for footer in section.Footers:
            footer.Range.Fields.Update()
    opened.Repaginate()
    page_count = opened.ComputeStatistics(2)
    for number in range(1, page_count + 1):
        start = opened.GoTo(What=1, Which=1, Count=number).Start
        end = opened.GoTo(What=1, Which=1, Count=number + 1).Start if number < page_count else opened.Content.End
        word_pages.append(opened.Range(start, end).Text)
    opened.Save()
    opened.ExportAsFixedFormat(str(XPS), 18)
finally:
    if opened is not None:
        opened.Close(False)
    word.Quit()

rendered = pymupdf.open(XPS)
image_counts = []
with ZipFile(XPS) as z:
    paths = sorted([n for n in z.namelist() if n.endswith('.fpage')],
                   key=lambda n: int(Path(n).stem))
    for name in paths:
        tree = ET.fromstring(z.read(name))
        image_counts.append(sum(1 for e in tree.iter() if e.tag.endswith('ImageBrush')))

pages = []
for index, pg in enumerate(rendered):
    text = word_pages[index] if index < len(word_pages) else pg.get_text()
    heading = next((s.strip() for s in text.splitlines() if re.match(r'^\d{2}\s', s.strip())),
                   'Cover' if index == 0 else 'Overflow')
    pages.append({'page': index + 1, 'words': len(re.findall(r'\S+', text)),
                  'images': image_counts[index], 'heading': heading})
    pg.get_pixmap(matrix=pymupdf.Matrix(.8, .8), alpha=False).save(QA / f'page-{index+1:02d}.png')

for first in range(0, len(rendered), 8):
    sheet = Image.new('RGB', (1240, 930), '#DDE4EB')
    draw = ImageDraw.Draw(sheet)
    for slot, index in enumerate(range(first, min(first + 8, len(rendered)))):
        im = Image.open(QA / f'page-{index+1:02d}.png').convert('RGB')
        im.thumbnail((290, 425))
        x, y = (slot % 4)*310 + 10, (slot // 4)*465 + 25
        sheet.paste(im, (x, y))
        draw.text((x, y - 17), f'Page {index+1}', fill='#17324D')
    sheet.save(QA / f'contact-{first//8+1}.png')

all_text = '\n'.join(word_pages)
def normalize(value):
    return ' '.join(value.split())

missing = [heading for heading in expected if normalize(heading) not in normalize(all_text)]
report = {
    'page_count': len(rendered), 'word_page_count': page_count,
    'within_requested_limit': len(rendered) <= 45,
    'missing_sections': missing,
    'overflow_pages': [p['page'] for p in pages if p['heading'] == 'Overflow'],
    'short_pages': [p['page'] for p in pages if p['words'] < 60],
    'pages': pages,
}
(QA / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
(QA / 'word-page-text.txt').write_text(all_text, encoding='utf-8')
(QA / 'rendered-text.txt').write_text('\n'.join(pg.get_text() for pg in rendered), encoding='utf-8')
print(json.dumps({k: v for k, v in report.items() if k != 'pages'}, indent=2, ensure_ascii=False))
print('Per-page report:', QA / 'report.json')
print('Layout inspection only:', XPS)
if not report['within_requested_limit'] or missing:
    raise SystemExit('DOCX needs layout/content correction; inspect the report')
