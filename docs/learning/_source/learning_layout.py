"""Layout for the independent inference-engineering course (DOCX only)."""
from pathlib import Path
from textwrap import dedent
import math

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / 'diagrams'
ASSETS.mkdir(exist_ok=True)
NAVY, TEAL, INK, PALE, GRAY = '17324D', '087F8C', '26384A', 'EAF4F5', 'F1F4F8'


def face(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/' + ('calibrib.ttf' if bold else 'calibri.ttf'), size)


def text(draw, xy, value, width, size=30, bold=False, color=INK):
    f = face(size, bold)
    x, y = xy
    for paragraph in value.split('\n'):
        words, line = paragraph.split(), ''
        for word in words:
            candidate = (line + ' ' + word).strip()
            if draw.textlength(candidate, font=f) > width and line:
                draw.text((x, y), line, font=f, fill='#' + color)
                y += size + 6
                line = word
            else:
                line = candidate
        draw.text((x, y), line, font=f, fill='#' + color)
        y += size + 6
    return y


def arrow(draw, a, b):
    draw.line([a, b], fill='#' + TEAL, width=5)
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    draw.polygon([b] + [(b[0] - 17 * math.cos(angle + d), b[1] - 17 * math.sin(angle + d)) for d in [-.5, .5]], fill='#' + TEAL)


def flow(name, nodes, caption, height=330):
    image = Image.new('RGB', (1500, height), 'white')
    draw = ImageDraw.Draw(image)
    n = len(nodes)
    step, gap = 1480 / n, 35
    for i, (title, detail) in enumerate(nodes):
        x, width = 10 + i * step, step - gap
        draw.rounded_rectangle((x, 35, x + width, height - 95), radius=16, fill='#' + PALE, outline='#' + TEAL, width=3)
        y = text(draw, (x + 15, 50), title, width - 30, 32, True)
        text(draw, (x + 15, y + 10), detail, width - 30, 28)
        if i < n - 1:
            arrow(draw, (x + width + 3, (height - 60) / 2), (x + step - 5, (height - 60) / 2))
    text(draw, (15, height - 67), caption, 1470, 29)
    image.save(ASSETS / (name + '.png'))


def make_diagrams():
    flow('scope-v2', [('Model', 'Learned numerical function'), ('Runtime', 'Execute supported operators'), ('Service', 'Schedule and stream requests'), ('Application', 'Use output for a real task')], 'Inference engineering connects numerical execution with reliable delivery.')
    flow('tensor-v2', [('Tensor', 'Values + shape + dtype'), ('Layout', 'Strides map indices to bytes'), ('Kernel', 'Read the right elements'), ('Output', 'Check shape and values')], 'Shape describes meaning; layout describes storage. Both must be correct.')
    flow('block-v2', [('Input x', 'Hidden features'), ('Attention', 'Norm, Q/K/V, context mixing'), ('Residual', 'Add input x'), ('MLP', 'Norm, gated feature mixing'), ('Residual', 'Add branch input')], 'Example pre-normalized decoder block; repeat with each layer\'s own weights.', height=390)
    flow('attention-v2', [('Query/key', 'q = [1, 0]; dot scores [1, 0]'), ('Scale', 'Divide by sqrt(2)'), ('Softmax', 'Weights about [0.67, 0.33]'), ('Mix values', 'v0=[10,0], v1=[0,10]; out=[6.7,3.3]')], 'A two-dimensional, two-position worked example — not a real model output.', height=390)
    flow('fusion-v2', [('Separate', 'Kernel A writes a temporary'), ('Separate', 'Kernel B reads and transforms it'), ('Fused', 'Keep intermediate values local'), ('Trade-off', 'Less traffic, more complex kernel')], 'Fusion can reduce launches and memory movement; measure occupancy and correctness.')
    flow('compile-v2', [('Framework', 'Operator graph and tensors'), ('Optimize', 'Fuse, specialize, plan memory'), ('Backend', 'Select compatible device kernels'), ('Execute', 'Dispatch and validate results')], 'Graph compilation is not training, and not the same as CUDA command-graph replay.')
    image = Image.new('RGB', (1500, 420), 'white'); draw = ImageDraw.Draw(image)
    text(draw, (15, 12), 'GPU MEMORY HIERARCHY — FAST STORAGE IS SMALL', 1450, 34, True)
    for i, (title, detail) in enumerate([('Registers', 'Per-thread local working values'), ('Shared memory', 'On-chip, coordinated thread-block workspace'), ('Caches', 'Hardware-managed reuse of recently accessed data'), ('Global/device memory', 'Large VRAM allocation; higher access cost')]):
        y = 77 + i * 77
        draw.rounded_rectangle((20, y, 1480, y + 65), radius=12, fill='#' + (PALE if i % 2 == 0 else GRAY))
        text(draw, (40, y + 12), title, 380, 31, True)
        text(draw, (440, y + 12), detail, 1000, 29)
    image.save(ASSETS / 'hierarchy-v2.png')
    image = Image.new('RGB', (1500, 440), 'white'); draw = ImageDraw.Draw(image)
    text(draw, (20, 15), 'CONTINUOUS BATCHING — REPLACE FINISHED REQUESTS', 1450, 34, True)
    for r, values in enumerate([['A', 'B', 'C'], ['A', 'B', 'C'], ['A', 'D', 'C'], ['A', 'D', 'E']]):
        x = 320 + r * 280
        text(draw, (x, 77), 'Step ' + str(r + 1), 230, 30, True)
        for slot, value in enumerate(values):
            y = 140 + slot * 70
            draw.rounded_rectangle((x, y, x + 235, y + 58), radius=12, fill='#' + (PALE if value in ['A', 'B', 'C'] else 'FFF5DF'), outline='#' + TEAL, width=2)
            text(draw, (x + 80, y + 10), value, 100, 31, True)
    text(draw, (20, 175), 'Each column is one model scheduling round.', 260, 29)
    text(draw, (20, 370), 'B finishes -> D joins. C finishes -> E joins. A continues without waiting for a fixed batch to end.', 1450, 29)
    image.save(ASSETS / 'batch-v2.png')
    image = Image.new('RGB', (1500, 340), 'white'); draw = ImageDraw.Draw(image)
    text(draw, (20, 15), 'PAGED KV: LOGICAL ORDER DOES NOT REQUIRE ADJACENT PHYSICAL BLOCKS', 1450, 32, True)
    for i, phys in enumerate([5, 1, 8]):
        x = 100 + i * 450
        draw.rounded_rectangle((x, 85, x + 300, 170), radius=12, fill='#' + PALE, outline='#' + TEAL, width=3)
        text(draw, (x + 15, 105), 'Logical block ' + str(i), 270, 30, True)
        arrow(draw, (x + 150, 174), (x + 150, 225))
        text(draw, (x + 15, 245), 'Physical block ' + str(phys), 300, 30)
    image.save(ASSETS / 'pages-v2.png')


make_diagrams()
doc = Document()
section = doc.sections[0]
section.page_width, section.page_height = Inches(8.27), Inches(11.69)
section.top_margin, section.bottom_margin = Inches(.64), Inches(.60)
section.left_margin = section.right_margin = Inches(.72)
section.header_distance = section.footer_distance = Inches(.27)
section.different_first_page_header_footer = True
normal = doc.styles['Normal']
normal.font.name, normal.font.size = 'Calibri', Pt(12)
normal.font.color.rgb = RGBColor.from_string(INK)
normal.paragraph_format.line_spacing = 1.05
normal.paragraph_format.space_after = Pt(5)
for style, size, color in [('Title', 40, NAVY), ('Heading 1', 22, NAVY), ('Heading 2', 13, TEAL), ('Heading 3', 12, NAVY)]:
    st = doc.styles[style]
    st.font.name, st.font.size = 'Calibri', Pt(size)
    st.font.bold = True; st.font.color.rgb = RGBColor.from_string(color)
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.space_before = Pt(8 if style != 'Heading 1' else 0)
    st.paragraph_format.keep_with_next = True
for name in ['List Bullet', 'List Number']:
    doc.styles[name].font.size = Pt(12)
    doc.styles[name].paragraph_format.space_after = Pt(4)
    doc.styles[name].paragraph_format.line_spacing = 1.05
doc.styles['Caption'].font.size = Pt(9)
doc.styles['Caption'].font.color.rgb = RGBColor.from_string('5D6B79')
doc.styles['Caption'].paragraph_format.space_after = Pt(6)
header = section.header.paragraphs[0]
header.text = 'INFERENCE ENGINEERING  /  INDEPENDENT LEARNING EDITION'
header.runs[0].font.size = Pt(8)
header.runs[0].font.color.rgb = RGBColor.from_string('5D6B79')
footer = section.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('Foundations to production  •  ').font.size = Pt(9)
for instruction in ['PAGE', 'NUMPAGES']:
    if instruction == 'NUMPAGES':
        footer.add_run(' / ').font.size = Pt(9)
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), instruction); footer._p.append(field)
doc.core_properties.title = 'Inference Engineering: From First Principles to Production'
doc.core_properties.subject = 'Independent beginner-to-advanced foundations with worked examples and a free study path'
doc.core_properties.author = 'Prepared with AI assistance for independent study'
titles = []


def p(value, style=None):
    return doc.add_paragraph(' '.join(dedent(value).strip().split()), style)


def h(value):
    return p(value, 'Heading 2')


def page(number, part, title, goal):
    k = p(part.upper()); k.runs[0].font.size = Pt(9); k.runs[0].font.bold = True; k.runs[0].font.color.rgb = RGBColor.from_string(TEAL)
    k.paragraph_format.page_break_before = True
    k.paragraph_format.space_after = Pt(4)
    p(f'{number:02d}  {title}', 'Heading 1')
    p('By the end: ' + goal, 'Subtitle')
    titles.append((number, title))


def bullets(values):
    for value in values: p(value, 'List Bullet')


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = 'Light Shading Accent 1'
    if widths: t.autofit = False
    for cell, value in zip(t.rows[0].cells, headers):
        cell.text = value
        shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), NAVY); cell._tc.get_or_add_tcPr().append(shd)
        for run in cell.paragraphs[0].runs: run.font.color.rgb = RGBColor(255, 255, 255); run.bold = True
    repeat = OxmlElement('w:tblHeader'); t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        for cell, value in zip(t.add_row().cells, values): cell.text = str(value)
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for index, cell in enumerate(row.cells):
            if widths: cell.width = Inches(widths[index])
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(4); para.paragraph_format.line_spacing = 1.04
                for run in para.runs: run.font.size = Pt(10.75)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def note(title, value):
    t = doc.add_table(rows=1, cols=1); cell = t.cell(0, 0)
    shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), PALE); cell._tc.get_or_add_tcPr().append(shd)
    para = cell.paragraphs[0]; para.paragraph_format.space_after = Pt(4)
    para.add_run(title + '  ').bold = True
    para.add_run(' '.join(dedent(value).strip().split()))
    for run in para.runs: run.font.size = Pt(10.75)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def code(value, caption='Conceptual pseudocode — not a complete executable'):
    p(caption, 'Caption')
    para = doc.add_paragraph(); para.paragraph_format.line_spacing = 1; para.paragraph_format.space_after = Pt(8)
    shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), GRAY); para._p.get_or_add_pPr().append(shd)
    run = para.add_run(dedent(value).strip()); run.font.name = 'Consolas'; run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor.from_string(NAVY)


def fig(name, caption):
    para = doc.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    shape = para.add_run().add_picture(str(ASSETS / (name + '.png')), width=Inches(6.65))
    shape._inline.docPr.set('descr', caption)
    p(caption, 'Caption')


def link(label, url, detail):
    para = doc.add_paragraph()
    hyp = OxmlElement('w:hyperlink'); hyp.set(qn('r:id'), para.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r'); props = OxmlElement('w:rPr')
    color = OxmlElement('w:color'); color.set(qn('w:val'), TEAL); props.append(color)
    props.append(OxmlElement('w:b'))
    underline = OxmlElement('w:u'); underline.set(qn('w:val'), 'single'); props.append(underline)
    run.append(props); txt = OxmlElement('w:t'); txt.text = label; run.append(txt); hyp.append(run); para._p.append(hyp)
    p(detail)
