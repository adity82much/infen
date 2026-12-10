"""Build the illustrated beginner guide. Requires python-docx and Pillow.

Run from any directory: python docs/learning/_source/build_guide.py
The optional render/inspection step uses Microsoft Word, not this script.
"""
from pathlib import Path
from textwrap import dedent
import math
import re

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / "diagrams"
ASSETS.mkdir(parents=True, exist_ok=True)
NAVY = "17324D"
TEAL = "087F8C"
GOLD = "E6AD38"
INK = "26384A"
MUTED = "5D6B79"
PALE = "EAF4F5"
GRAY = "F1F4F8"
WHITE = "FFFFFF"
FONT_DIR = Path("C:/Windows/Fonts")


def font(size, bold=False):
    candidates = [FONT_DIR / ("calibrib.ttf" if bold else "calibri.ttf"),
                  FONT_DIR / ("arialbd.ttf" if bold else "arial.ttf")]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def canvas(name, height=560):
    im = Image.new("RGB", (1500, height), "white")
    return im, ImageDraw.Draw(im), ASSETS / f"{name}.png"


def wrapped(draw, text, width, face):
    lines = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split():
            trial = f"{current} {word}".strip()
            if draw.textlength(trial, font=face) > width and current:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    return lines


def label(draw, xy, text, width, size=30, fill=INK, bold=False, center=False):
    face = font(size, bold)
    x, y = xy
    lines = wrapped(draw, text, width, face)
    for line in lines:
        xx = x + (width - draw.textlength(line, font=face)) / 2 if center else x
        draw.text((xx, y), line, font=face, fill=f"#{fill}")
        y += size + 7
    return y


def box(draw, rect, title, detail="", fill=PALE, edge=TEAL, size=29):
    x1, y1, x2, y2 = rect
    draw.rounded_rectangle(rect, radius=18, fill=f"#{fill}", outline=f"#{edge}", width=3)
    y = label(draw, (x1 + 15, y1 + 16), title, x2 - x1 - 30, size, bold=True, center=True)
    if detail:
        label(draw, (x1 + 15, y + 7), detail, x2 - x1 - 30, size - 5, center=True)


def arrow(draw, start, end, fill=TEAL, width=5):
    draw.line([start, end], fill=f"#{fill}", width=width)
    theta = math.atan2(end[1] - start[1], end[0] - start[0])
    points = [end]
    for offset in [-0.5, 0.5]:
        points.append((end[0] - 17 * math.cos(theta + offset), end[1] - 17 * math.sin(theta + offset)))
    draw.polygon(points, fill=f"#{fill}")


def make_diagrams():
    im, d, path = canvas("request", 470)
    items = [("1  Format", "messages -> chat text"), ("2  Tokenize", "text -> integer IDs"),
             ("3  Prefill", "process the prompt"), ("4  Select", "scores -> next token")]
    for i, (title, detail) in enumerate(items):
        x = 15 + i * 375
        box(d, (x, 28, x + 335, 160), title, detail)
        if i < 3:
            arrow(d, (x + 337, 94), (x + 372, 94))
    box(d, (390, 270, 725, 410), "5  Decode text", "token bytes -> visible text")
    box(d, (790, 270, 1130, 410), "6  Model decode", "consume token; predict next")
    arrow(d, (1297, 162), (1297, 230))
    arrow(d, (1297, 230), (560, 230))
    arrow(d, (560, 230), (560, 267))
    arrow(d, (727, 340), (785, 340))
    arrow(d, (1130, 340), (1340, 340))
    arrow(d, (1340, 340), (1340, 163))
    label(d, (20, 308), "Repeat until EOS, token budget, cancellation, or context limit.", 320, 27)
    im.save(path)

    im, d, path = canvas("transformer", 600)
    box(d, (18, 190, 238, 330), "Hidden state", "[T, 1024]")
    box(d, (305, 50, 780, 215), "Attention branch", "RMSNorm -> Q/K/V -> Q/K norm -> RoPE -> GQA -> output projection")
    box(d, (305, 360, 780, 525), "MLP branch", "RMSNorm -> gate/up -> SiLU x up -> down projection")
    box(d, (865, 90, 1080, 190), "Add residual", "x + attention")
    box(d, (865, 400, 1080, 500), "Add residual", "x + MLP")
    box(d, (1170, 190, 1480, 330), "Next layer", "repeat 28 times")
    arrow(d, (240, 245), (280, 245)); arrow(d, (280, 245), (280, 128)); arrow(d, (280, 128), (303, 128))
    arrow(d, (780, 130), (860, 130))
    arrow(d, (140, 187), (140, 15)); arrow(d, (140, 15), (970, 15)); arrow(d, (970, 15), (970, 88))
    arrow(d, (970, 192), (970, 285)); arrow(d, (970, 285), (280, 285)); arrow(d, (280, 285), (280, 435)); arrow(d, (280, 435), (303, 435))
    arrow(d, (780, 440), (860, 440))
    arrow(d, (1110, 140), (1110, 445)); arrow(d, (1081, 140), (1110, 140)); arrow(d, (1110, 445), (1082, 445))
    arrow(d, (970, 501), (970, 565)); arrow(d, (970, 565), (1310, 565)); arrow(d, (1310, 565), (1310, 332))
    label(d, (24, 550), "A block transforms representations; it does not generate a full sentence.", 860, 25)
    im.save(path)

    im, d, path = canvas("attention", 510)
    labels = ["The", "cat", "sat", "."]
    cell, x0, y0 = 76, 170, 95
    for i, word in enumerate(labels):
        label(d, (x0 + i * cell, 38), word, cell, 25, center=True)
        label(d, (45, y0 + i * cell + 18), word, 105, 25)
        for j in range(4):
            r = (x0 + j * cell, y0 + i * cell, x0 + (j + 1) * cell - 5, y0 + (i + 1) * cell - 5)
            d.rounded_rectangle(r, radius=8, fill=f"#{TEAL if j <= i else 'DFE5EB'}")
            label(d, (r[0], r[1] + 19), "yes" if j <= i else "no", cell - 5, 24, fill=WHITE if j <= i else MUTED, center=True)
    label(d, (42, 424), "Rows: current query  |  Columns: available keys", 580, 25)
    box(d, (620, 62, 1460, 192), "Attention chooses relevant context", "Query matches keys; softmax weights mix values.")
    box(d, (620, 240, 1460, 370), "Qwen3-0.6B uses grouped-query attention", "16 query heads share 8 key/value heads: 2 queries per KV head.")
    label(d, (645, 409), "No future-token peeking, including inside prefill tiles.", 780, 27, bold=True)
    im.save(path)

    im, d, path = canvas("prefill", 445)
    label(d, (20, 20), "PROMPT / PREFILL", 520, 29, bold=True)
    for i in range(6):
        box(d, (25 + i * 95, 85, 105 + i * 95, 165), f"P{i+1}", size=25)
    box(d, (650, 68, 1030, 185), "Prompt processed in tiles", "Causal; weights reused across rows")
    arrow(d, (590, 125), (645, 125)); arrow(d, (1035, 125), (1090, 125))
    box(d, (1100, 85, 1450, 170), "Predict token A", size=27)
    label(d, (20, 234), "GENERATED TOKENS / DECODE", 850, 29, bold=True)
    for i, (title, detail) in enumerate([("Consume A", "predict B"), ("Consume B", "predict C"), ("Consume C", "predict D")]):
        x = 220 + i * 420
        box(d, (x, 300, x + 330, 425), title, detail)
        if i < 2:
            arrow(d, (x + 333, 360), (x + 411, 360))
    im.save(path)

    im, d, path = canvas("cache", 440)
    label(d, (25, 22), "EVERY LAYER HAS ITS OWN K AND V CACHE", 1300, 30, bold=True)
    for row, title in enumerate(["Layer 0 / K", "Layer 0 / V", "Layer 1 / K", "Layer 1 / V"]):
        y = 95 + row * 65
        label(d, (25, y + 11), title, 255, 26)
        for col in range(8):
            color = TEAL if col < 4 else GOLD if col == 4 else GRAY
            d.rounded_rectangle((290 + col * 110, y, 388 + col * 110, y + 50), radius=8, fill=f"#{color}")
            label(d, (291 + col * 110, y + 10), str(col), 95, 23, WHITE if col < 4 else INK, center=True)
    label(d, (1195, 110), "0-3: committed\n4: candidate\n5-7: reserved", 285, 26)
    label(d, (25, 365), "Commit position 4 only after the complete forward succeeds; stale bytes stay invisible on failure.", 1450, 27)
    im.save(path)

    im, d, path = canvas("memory", 340)
    label(d, (25, 22), "6,144 MiB GPU CAPACITY — NOT A LIVE MEMORY MEASUREMENT", 1450, 30, bold=True)
    x, y, w = 25, 95, 1450
    segments = [(1137, TEAL, "Weights\n1,137 MiB"), (448, GOLD, "KV\n448"), (4559, GRAY, "Everything else + remaining capacity\nScratch, driver, display and other applications")]
    for amount, color, text in segments:
        ww = w * amount / 6144
        d.rectangle((x, y, x + ww - 3, y + 125), fill=f"#{color}")
        label(d, (x + 8, y + 23), text, ww - 16, 25, WHITE if color == TEAL else INK, center=True)
        x += ww
    label(d, (25, 264), "Qwen3-0.6B • packed BF16 weights • context 2048 • FP32 KV storage", 1450, 28)
    im.save(path)

    im, d, path = canvas("gpu", 410)
    box(d, (20, 40, 410, 170), "CPU / host", "Validate, tokenize, record commands, handle text")
    box(d, (555, 40, 1465, 170), "GPU / device", "Persistent weights + activations + per-session KV")
    arrow(d, (412, 105), (552, 105))
    label(d, (25, 215), "ONE DOT PRODUCT, MANY LANES", 1400, 29, bold=True)
    for i in range(8):
        x = 25 + i * 165
        box(d, (x, 278, x + 145, 372), f"Lane {i}", "partial sum", size=25)
    label(d, (1360, 265), "...\n64 lanes\nreduce", 135, 24)
    im.save(path)

    im, d, path = canvas("ownership", 415)
    box(d, (410, 25, 1090, 150), "Engine — load once", "Immutable model weights + config + tokenizer")
    for i, title in enumerate(["Session A", "Session B", "Session C"]):
        x = 25 + i * 505
        box(d, (x, 245, x + 450, 385), title, "Private KV + scratch + history + generation state")
        arrow(d, (750, 153), (x + 225, 241))
    im.save(path)

    im, d, path = canvas("serving", 400)
    for i, (title, detail) in enumerate([("Client", "chat / API consumer"), ("API boundary", "validate + authenticate"), ("Bounded queue", "admit + schedule"), ("Engine + session", "execute + stream")]):
        x = 20 + i * 375
        box(d, (x, 70, x + 330, 225), title, detail, size=28)
        if i < 3:
            arrow(d, (x + 332, 145), (x + 371, 145))
    arrow(d, (1310, 250), (180, 250))
    label(d, (275, 295), "Stream tokens back; propagate disconnects/cancellation; log metrics, not private prompts.", 1000, 28, center=True)
    im.save(path)


make_diagrams()
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
sec.top_margin = Inches(0.68)
sec.bottom_margin = Inches(0.63)
sec.left_margin = sec.right_margin = Inches(0.72)
sec.header_distance = sec.footer_distance = Inches(0.28)
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor.from_string(INK)
normal.paragraph_format.space_after = Pt(7)
normal.paragraph_format.line_spacing = 1.12
for name, size, color in [("Title", 44, NAVY), ("Heading 1", 23, NAVY), ("Heading 2", 13, TEAL), ("Heading 3", 12, NAVY)]:
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor.from_string(color)
    st.font.bold = True
    st.paragraph_format.space_before = Pt(9 if name != "Heading 1" else 0)
    st.paragraph_format.space_after = Pt(7)
    st.paragraph_format.keep_with_next = True
for name in ["List Bullet", "List Number"]:
    st = doc.styles[name]
    st.font.size = Pt(12)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.06
caption = doc.styles["Caption"]
caption.font.name = "Calibri"
caption.font.size = Pt(9)
caption.font.color.rgb = RGBColor.from_string(MUTED)
caption.paragraph_format.space_after = Pt(8)
sec.different_first_page_header_footer = True
hp = sec.header.paragraphs[0]
hp.text = "INFEN  /  INFERENCE ENGINEERING FOUNDATIONS"
hp.runs[0].font.size = Pt(8)
hp.runs[0].font.color.rgb = RGBColor.from_string(MUTED)
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
fp.add_run("Learning edition  •  ").font.size = Pt(9)


def field(par, instruction):
    r = par.add_run()
    r.font.size = Pt(9)
    element = OxmlElement("w:fldSimple")
    element.set(qn("w:instr"), instruction)
    r._r.addnext(element)


field(fp, "PAGE")
fp.add_run(" / ").font.size = Pt(9)
field(fp, "NUMPAGES")
settings = doc.settings.element
update = OxmlElement("w:updateFields")
update.set(qn("w:val"), "true")
settings.append(update)
doc.core_properties.title = "Inference Engineering Foundations — An Infen Learning Guide"
doc.core_properties.subject = "Beginner foundations, Qwen3, Rust, Vulkan, GPU memory and responsible production serving"
doc.core_properties.author = "Prepared with AI assistance for the Infen project learner"
doc.core_properties.keywords = "infen, inference, Qwen3, Vulkan, RTX 3050, learning"
page_titles = []


def clean(text):
    return " ".join(dedent(text).strip().split())


def p(text, style=None):
    return doc.add_paragraph(clean(text), style)


def h(text):
    return p(text, "Heading 2")


def bullets(items):
    for item in items:
        p(item, "List Bullet")


def table(headers, rows, sizes=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Shading Accent 1"
    t.autofit = False
    if sizes:
        for cell, width in zip(t.rows[0].cells, sizes):
            cell.width = Inches(width)
    for cell, value in zip(t.rows[0].cells, headers):
        cell.text = value
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), NAVY); tcpr.append(shd)
        for r in cell.paragraphs[0].runs:
            r.font.color.rgb = RGBColor.from_string(WHITE)
            r.font.bold = True
    repeat = OxmlElement("w:tblHeader")
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in rows:
        cells = t.add_row().cells
        for i, (cell, value) in enumerate(zip(cells, row)):
            cell.text = str(value)
            if sizes:
                cell.width = Inches(sizes[i])
    for row in t.rows:
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(4)
                para.paragraph_format.line_spacing = 1.04
                for run in para.runs:
                    run.font.size = Pt(10.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return t


def code(text, language="Illustrative pseudocode"):
    p(language, "Caption")
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(8)
    par.paragraph_format.line_spacing = 1.0
    pp = par._p.get_or_add_pPr()
    shading = OxmlElement("w:shd"); shading.set(qn("w:fill"), GRAY); pp.append(shading)
    ind = OxmlElement("w:ind"); ind.set(qn("w:left"), "140"); ind.set(qn("w:right"), "140"); pp.append(ind)
    run = par.add_run(dedent(text).strip())
    run.font.name = "Consolas"
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor.from_string(NAVY)
    return par


def note(title, text, warning=False):
    t = doc.add_table(rows=1, cols=1)
    cell = t.cell(0, 0)
    shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), "FFF5DF" if warning else PALE)
    cell._tc.get_or_add_tcPr().append(shd)
    para = cell.paragraphs[0]
    para.paragraph_format.space_after = Pt(5)
    run = para.add_run(title + "  "); run.bold = True; run.font.color.rgb = RGBColor.from_string(NAVY)
    para.add_run(clean(text))
    for run in para.runs:
        run.font.size = Pt(10.5)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def fig(name, caption):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    shape = par.add_run().add_picture(str(ASSETS / f"{name}.png"), width=Inches(6.65))
    shape._inline.docPr.set("descr", caption)
    p(caption, "Caption")


def page(number, part, title, goal):
    doc.add_page_break()
    k = p(part.upper())
    k.paragraph_format.space_after = Pt(4)
    k.runs[0].font.size = Pt(9)
    k.runs[0].font.bold = True
    k.runs[0].font.color.rgb = RGBColor.from_string(TEAL)
    p(f"{number:02d}  {title}", "Heading 1")
    p("You will learn: " + goal, "Subtitle")
    page_titles.append((number, title))


# Cover — no claim of repository authorship.
p("A PRACTICAL, BEGINNER-FRIENDLY LEARNING GUIDE").runs[0].font.color.rgb = RGBColor.from_string(TEAL)
doc.add_paragraph("Inference\nEngineering\nFoundations", "Title")
p("From basic ML knowledge to understanding a local language-model runtime", "Subtitle")
doc.add_paragraph()
fig("request", "The central idea: turn text into tokens, execute a trained model, and stream the next tokens reliably.")
note("Your concrete example", "Infen • Rust • Qwen3-0.6B • Vulkan • RTX 3050 6GB • 32GB system RAM")
p("This is a foundations guide, not a file-by-file code tour. It explains the concepts you need before tracing the Infen folder. Existing capabilities, measured results and proposed production work are kept separate.")
p("Prepared from the supplied repository and its local RTX 3050 measurement notes. Code samples labelled pseudocode teach an idea; they are not replacements for the Rust implementation.")
p("A note on presenting the project: acknowledge the repository you started from and explain the parts you studied, tested or adapted. Understanding and demonstrated engineering work are stronger than claiming someone else's implementation as your own.")
p("Learning edition • October 2026", "Caption")

page(2, "Start here", "How to use this guide", "what to study first, what to skip initially, and what project readiness means.")
p("You do not need to master every transformer equation before opening this project. You do need to explain the data flow, where the memory goes, why generation is sequential, and how to prove an optimization did not break the answer.")
table(["Study pass", "Sections", "Your target"], [
    ["1 — Follow the data", "03–10", "Explain one prompt-to-answer journey in your own words."],
    ["2 — Understand the machine", "11–20", "Budget memory and separate CPU/GPU work, latency and throughput."],
    ["3 — Engineer responsibly", "21–32", "Test, evaluate, deploy carefully and defend your actual project scope."],
], [1.4, 1.1, 4.1])
h("Use the recurring labels")
bullets(["Infen connection: an observation supported by the current source or local measurement notes.",
         "Production extension: useful engineering that is not already implemented in this repository.",
         "Try it / self-check: a short question or calculation. Answers appear in section 31."])
h("The minimum mental model")
p("Model weights are learned numbers. The engine is software that runs those numbers. A session is one request's changing state. The GPU executes parallel numerical work; the CPU coordinates it. A server is an additional layer that accepts requests and manages scarce resources.")
note("Do not memorize filenames yet", "First learn the responsibilities. Later, engine.rs, session.rs, tokenizer/, model/ and backend/vulkan/ will have a clear purpose rather than feeling like a pile of code.")
p("Read in three manageable sessions, and pause to sketch the pipeline yourself. Sections 29–31 provide your study plan, presentation boundaries and readiness questions. Section 32 lists the small set of source documents worth reading next.")

page(3, "Foundations / domain", "What inference engineering actually is", "the difference between learning a model, running it and serving it.")
p("In training, a model sees examples, calculates an error, and changes its weights using gradients. In inference, the weights normally stay fixed. The program applies them to new input and produces predictions. Your project is about inference, not training Qwen from scratch.")
table(["Term", "Plain-language meaning", "In your project"], [
    ["Model", "A mathematical architecture plus learned parameters.", "Qwen3-0.6B, a decoder-only transformer."],
    ["Checkpoint", "Files containing the trained parameters and configuration.", "External safetensors and tokenizer assets."],
    ["Engine/runtime", "Software that loads, validates and executes the model.", "Infen's Rust library and CPU/Vulkan paths."],
    ["Frontend", "The interface through which a person or program uses it.", "Chat TUI and non-interactive generate command."],
    ["Serving layer", "A request boundary, queue, scheduler and response transport.", "An HTTP service would be additional work."],
], [1.0, 3.1, 2.5])
h("Why this is an engineering domain")
p("A trained model may be mathematically correct yet fail to run because its files are incompatible, its tensors exceed a GPU limit, memory runs out, or two requests accidentally share mutable state. It may run but be slow because buffers are repeatedly allocated or CPU/GPU transfers dominate. Inference engineering solves these execution problems while preserving model behavior.")
p("For image classification, one forward pass may produce one label. For a language model, one prompt leads to many successive next-token decisions. That repeated loop makes cache management, streaming and per-token overhead especially important.")
note("Useful analogy", "The model is a learned numerical recipe; the checkpoint is its saved form; the engine is the kitchen executing it; serving manages the orders. A better kitchen does not automatically make the recipe more knowledgeable.")

page(4, "Foundations / data flow", "One request, end to end", "what happens between typing a question and seeing a reply.")
fig("request", "Request flow. The first next-token prediction comes from prefill; later predictions consume generated tokens.")
bullets(["Before requests: validate files, load weights, create GPU pipelines, and allocate a session. This can take seconds and should not be repeated per token.",
         "Format: combine system, user and assistant roles using the checkpoint's expected chat template.",
         "Tokenize: convert that text into vocabulary IDs. An ID is a lookup index, not the semantic meaning itself.",
         "Prefill: process the prompt and populate key/value caches. The final prompt position predicts the first reply token.",
         "Select and emit: choose a token from scores and incrementally decode its bytes into visible text.",
         "Decode loop: feed the selected token back into the model, update cache visibility, and choose the following token.",
         "Finish: stop on a configured stop ID, reply budget, context limit or cancellation."])
h("A detail that prevents confusion")
p("The model does not write a paragraph in one step. It repeatedly predicts what token should come next, conditional on the prompt and the tokens already generated. Streaming simply reveals those decisions as they become available.")
note("Infen connection", "Engine construction is separate from Session generation. The chat UI runs inference on a worker thread; its responsiveness does not mean that two model requests execute concurrently on the GPU.")
p("Self-check: why would loading the checkpoint inside every token step make an otherwise fast model unusable?")

page(5, "Foundations / numerical building blocks", "Tensors, shapes and matrix multiplication", "the small amount of linear algebra needed to read inference code.")
p("A tensor is a numerical array with a shape: a scalar has no axes, a vector has one, a matrix has two, and a higher-rank tensor has more. The shape tells you what an axis represents. Most bugs in a model port are not mysterious AI failures; they are incorrect dimensions, offsets or layouts.")
table(["Symbol", "Meaning", "Qwen3-0.6B value"], [
    ["T", "Tokens being processed in this chunk", "Varies; not the full model context limit"],
    ["D / I", "Hidden width / MLP intermediate width", "1024 / 3072"],
    ["L", "Number of decoder layers", "28"],
    ["Hq / Hkv / Dh", "Query heads / KV heads / head width", "16 / 8 / 128"],
    ["V", "Vocabulary size", "151,936"],
], [1.2, 3.35, 2.05])
p("A linear projection mixes input features using a learned weight matrix. Infen stores a projection W as [output_width, input_width]. For a batch of rows X, the conceptual result is Y = X × Wᵀ. During one-token decode, this is a matrix-vector product, usually called GEMV; multiple token rows use matrix-matrix work, or GEMM.")
code('''
    # Runnable Python: one tiny matrix-vector projection
    x = [2.0, -1.0]
    W = [[1.0, 3.0], [4.0, 2.0]]  # two output rows
    y = [sum(w * v for w, v in zip(row, x)) for row in W]
    print(y)  # [-1.0, 6.0]
''', "Runnable toy Python — no ML package required")
p("Row-major storage means one row's values are adjacent in memory. A kernel must still know row count, column count and strides; an array of bytes does not carry those meanings by itself.")
note("Important Qwen shape trap", "The query width is Hq × Dh = 2048, not D = 1024. Do not assume every transformer projection keeps the hidden width.")

page(6, "Foundations / the model", "Inside a decoder-only transformer", "the recurring block that the engine executes, rather than trains.")
p("Token IDs first select embedding rows: each ID becomes a vector of learned features. A series of decoder blocks transforms those vectors. Finally, a vocabulary projection produces one score per possible next token. Each block uses attention to mix context and an MLP to transform features.")
fig("transformer", "Simplified Qwen3 block. Residual connections carry the original representation around each branch.")
bullets(["RMSNorm keeps feature magnitudes under control using root-mean-square normalization and a learned scale. It is not batch normalization.",
         "Attention exchanges information between token positions; its internal projections produce queries, keys and values.",
         "The MLP uses separate gate and up projections, computes SiLU(gate) × up, then projects down. This is the SwiGLU-style gated branch.",
         "Residual additions preserve and refine the previous hidden state rather than replacing it completely."])
h("The final output head")
p("In the supported tied-embedding configuration, the input embedding matrix is also used for the output vocabulary projection. That avoids storing a second independent matrix. With 151,936 vocabulary rows, this final head is substantial work even for a small model.")
note("Infen connection", "The kernels implement projections, RMSNorm, RoPE, attention, residual addition and SwiGLU. You do not need to derive backpropagation to understand this forward path.")

page(7, "Foundations / attention", "Attention, causal masking and position", "why Q/K/V and position numbers matter to correct generation.")
p("A query describes what the current position is looking for. A key describes what another position offers. A value contains information that can be mixed into the current representation. These are learned projections of the hidden features, not manually assigned labels.")
code('''
    score[j] = dot(query, key[j]) / sqrt(head_width)
    probability = softmax(scores_for_allowed_positions)
    output = sum(probability[j] * value[j] for j in allowed)
''', "Conceptual attention — vectors and arrays, not scalar-only Python")
fig("attention", "Causal attention allows only earlier/current positions. Multiple query heads can share a smaller set of KV heads.")
p("Softmax turns scores into nonnegative mixing weights that add up to one. A stable implementation subtracts the maximum score before exponentiating, avoiding needless overflow. The probabilities are attention weights; they are not a guarantee that an answer is factually correct.")
p("RoPE, or rotary position embedding, rotates parts of Q and K using factors derived from their absolute token position. If cached decode uses the wrong position, its attention no longer matches full-prefix execution. A chunk beginning at position p must use positions p, p+1, and so on.")
note("Infen connection", "Qwen3-0.6B has 16 query heads and 8 KV heads. Its Vulkan path prepares RoPE factors once per tile and reuses them across heads and layers. Prefill must still mask future positions inside that tile.")

page(8, "Foundations / text boundary", "Tokens and chat templates are not optional", "why correct math can still produce poor text when the input format is wrong.")
p("A token is not necessarily a word. It may be a common word, word fragment, punctuation or bytes that combine with another token. A tokenizer maps text to the exact IDs used when the model was trained. Swapping in a different vocabulary can make the same integer refer to the wrong learned embedding.")
h("Byte-level BPE, in simple terms")
p("Byte-pair encoding starts from small units and applies learned merge rules to form common sequences. Infen implements the supported Qwen byte-level BPE behavior, including special-token handling. Byte boundaries and Unicode character boundaries are different, so streaming decoding may need to hold an incomplete UTF-8 sequence until later bytes arrive.")
code('''
    <|im_start|>system
    You are a helpful assistant.<|im_end|>
    <|im_start|>user
    Explain a GPU in one sentence.<|im_end|>
    <|im_start|>assistant
''', "Illustrative Qwen chat prefix — model-specific, not a universal protocol")
p("The role delimiters tell a chat-tuned model who is speaking. A generation prefix marks where the assistant should continue. Infen's pinned Qwen3 non-thinking format additionally ends an empty <think> block before the answer. A different checkpoint, such as the 2507 non-thinking Instruct variant, needs its own verified template rather than blindly reusing that suffix.")
bullets(["Context size counts tokens, including template and conversation overhead, not characters.",
         "EOS means end-of-sequence; a configured stop token finishes generation without appearing as ordinary user text.",
         "Raw generate is a continuation interface. Chat supplies conversational formatting and history management."])
note("Infen boundary", "The formatter supports text-only system/user/assistant messages. It is not a general Jinja interpreter and does not implement tool calls or multimodal input.")

page(9, "Foundations / execution phases", "Prefill and decode: two different workloads", "why prompt speed and reply speed should be measured separately.")
fig("prefill", "Prompt tokens can reuse weights across a tile. Generated tokens have a dependency chain: B depends on A.")
p("Prefill processes a known prompt. Several rows can be worked on together while causal attention prevents future-token leakage. This often benefits from matrix-matrix kernels that reuse each loaded weight across multiple token rows. For ordinary generation, only the final prompt position needs vocabulary scores.")
p("Decode advances the generated sequence. In ordinary greedy generation, the engine must first choose token A before it can process A to predict B. The GPU can parallelize the many operations within one step, but it cannot simply generate all unknown future tokens independently.")
table(["Concept", "What it controls", "Not the same as"], [
    ["Context capacity", "Maximum stored input positions for the session", "Prompt length or number of GPU lanes"],
    ["Prefill chunk", "Prompt tokens handled in one model invocation", "Number of independent users"],
    ["GPU tile", "Small group of token rows used by a kernel", "A full context window"],
    ["Serving batch", "Work from several requests scheduled together", "Infen's eight-token prefill tile"],
], [1.4, 3.25, 1.95])
note("Infen connection", "The GPU executor uses tiles of up to eight prompt tokens. The CLI also chunks prefill for cooperative cancellation. These are two levels of grouping; neither provides continuous multi-request batching.")
p("Self-check: a model can have excellent prefill throughput yet poor time between generated tokens. Which phase would a 28 tokens/second decode number describe?")

page(10, "Foundations / cached state", "The KV cache: saved work, not learned memory", "what is cached, what grows and why reset does not retrain the model.")
p("Without a KV cache, the engine could repeatedly recompute the entire prefix to predict each next token. With a cache, previous positions' keys and values are kept for every layer. New queries still attend to those stored positions, but old K/V projections do not need to be regenerated during every decode step.")
fig("cache", "Illustrative cache positions. K and V are separate arrays; each token cell really contains multiple heads and dimensions.")
bullets(["The cache stores K and V, not model weights and not a searchable text database.",
         "It belongs to one session. Sharing a mutable cache across unrelated users would mix their context and corrupt results.",
         "Longer visible context means more cache and more attention work. Caching does not make all long-context costs disappear.",
         "Reset clears logical visibility. The implementation may retain allocations and overwrite old positions rather than immediately erasing every byte."])
h("Two kinds of reuse that are often confused")
p("Reuse within one generation means cached token-by-token decoding. Cross-turn prefix caching means retaining a matching conversation prefix between separate chat turns. Infen implements the first. Its current chat resets KV visibility and prefills the formatted conversation again on each turn; it does not implement the second.")
note("Why this matters", "A model's advertised context length is a configuration limit, not proof that your GPU can allocate or efficiently process that many tokens.")
p("Self-check: does changing a session's context from 2048 to 4096 change the learned model parameters? What resource does it increase instead?")

page(11, "Systems / memory", "Budget VRAM before choosing a model", "the difference between fitting weights and fitting a complete request.")
p("Your laptop has two separate budgets: 32GB system RAM, used by the operating system and host program, and 6GB GPU VRAM, used by GPU resources. They are not one interchangeable 38GB pool. A CPU-offload design can transfer some work to RAM, but Infen does not currently implement that mechanism.")
code('''
    GPU memory ≈ weights + KV cache + activations/scratch
                 + readback/metadata + driver/other usage
    KV bytes = layers × 2 × context × KV_heads × head_dim
               × bytes_per_cache_element
''', "Memory planning equations — approximate total, exact basic KV payload")
p("For the current model, FP32 KV at context 2048 is 28 × 2 × 2048 × 8 × 128 × 4 = 469,762,048 bytes = 448 MiB. At 4096 it is 896 MiB. Reducing weight precision does not automatically reduce this cache, because Infen's KV elements remain FP32.")
fig("memory", "A payload budget, not measured free memory. Driver allocations and scratch consume some of the remaining region.")
table(["Current 0.6B weight storage", "Estimated resident payload"], [
    ["F32", "2273.75 MiB"], ["Packed BF16", "1137.0 MiB"],
    ["Experimental Q8 / Q4", "639.67 / 355.48 MiB"],
], [3.7, 2.9])
p("Use bytes consistently: MiB means 2²⁰ bytes and GiB means 2³⁰; GB usually means 10⁹. Small matrices, block scales, padding and tied-weight sharing make actual storage differ from a simple model-name estimate.")
note("Loading has its own peak", "Infen reads BF16 checkpoint bytes and materializes host F32 weights. It drops the checkpoint byte buffer before GPU upload, then releases host weights after successful upload. Peak RAM and steady VRAM are different measurements.")

page(12, "Systems / precision", "F32, FP16 and BF16: storage versus arithmetic", "what a precision label does—and does not—promise.")
p("A floating-point number approximates a real value using a sign, exponent and fraction. More fraction bits usually provide finer precision; more exponent bits allow a wider range of magnitudes. That distinction explains why FP16 and BF16 are not interchangeable names for the same 16-bit format.")
table(["Format", "Bytes/value", "Typical property", "Infen behavior"], [
    ["FP32 / f32", "4", "Wide range and relatively fine precision", "CPU arithmetic, GPU accumulation, activations and KV"],
    ["FP16", "2", "More fraction precision than BF16; narrower range", "Not an implemented weight option here"],
    ["BF16", "2", "FP32-like exponent range; fewer fraction bits", "Checkpoint dtype; optional packed GPU storage"],
    ["Q8 / Q4", "About 1 / 0.5 plus metadata", "Integer codes reconstruct approximate weights", "Experimental GPU weight formats"],
], [1.1, 1.0, 2.25, 2.25])
h("A crucial distinction")
p("Weight storage tells you how learned values are kept in memory. Arithmetic precision tells you how operations accumulate intermediate results. An engine can store BF16 weights, decode them into f32 inside a shader and perform FP32 sums. That is what the current Infen Vulkan path does; it is not native BF16 Tensor Core computation.")
p("The source checkpoint already contains BF16 values. Converting those values to f32 is exact. Packing them back into BF16 preserves those checkpoint values. It does not make the original trained model infinitely precise, nor does it guarantee identical results across different floating-point reduction orders.")
h("Why reduction order matters")
p("On a computer, (a + b) + c can differ slightly from a + (b + c). Parallel reductions regroup additions; independent accumulators can reduce dependency chains. Small numerical differences are expected, but large or growing errors require investigation. Near-tied vocabulary scores can turn a tiny difference into a different greedy token.")
note("Correct way to describe this project", "Packed BF16 lowers weight storage and memory traffic while preserving source checkpoint values. Speed improvement is a measurement, not a property guaranteed by the word BF16.")

page(13, "Systems / quantization", "Quantization: smaller weights, explicit trade-offs", "how integer codes approximate weights and why smaller can still be slower.")
p("Quantization replaces many floating-point weights with a limited set of integer codes plus a reconstruction rule. In blockwise quantization, a small group shares a scale. Large weights help set that scale; rounding smaller weights to nearby codes introduces error. That error can affect generated output.")
code('''
    # Runnable toy Python: symmetric four-bit-style coding
    weights = [-0.70, -0.23, 0.0, 0.36, 0.70]
    scale = max(abs(w) for w in weights) / 7
    codes = [max(-7, min(7, round(w / scale))) for w in weights]
    restored = [q * scale for q in codes]
    print(codes)     # [-7, -2, 0, 4, 7]
    print(restored)  # approximations, not the original weights
''', "Runnable toy Python — Infen uses Rust rounding and packed bytes")
p("Infen's Q8/Q4 layouts share one f32 scale per 32 weights. A Q8 block occupies 32 code bytes + 4 scale bytes = 36 bytes. A Q4 block occupies 16 code bytes + 4 scale bytes = 20 bytes. Thus Q4 is 0.625 bytes/weight before final-block padding, not exactly 0.5. Small normalization vectors stay f32.")
h("Why speed is not guaranteed")
bullets(["Fewer bytes can reduce memory traffic and allow a larger model to fit.",
         "Unpacking bits, finding a block scale and reconstructing values also cost instructions.",
         "A fast implementation needs the memory layout and kernel to work together; simply shrinking a file is insufficient.",
         "A format name describes a particular layout. Infen Q4 is not GGUF Q4_K_M, GPTQ or AWQ."])
note("Measure quality as well as speed", "The local 0.6B Q4 sweep changed the text substantially. That is evidence for caution, not proof that every quantized model is bad. A 4B Q8 model remains an unvalidated candidate until loaded and evaluated.", warning=True)
p("Self-check: how many bytes do 64 weights use in Infen Q4, excluding extra alignment?")

page(14, "Systems / hardware", "CPU and GPU: divide the work intelligently", "what your RTX 3050 contributes and what still happens on the host.")
p("A CPU is good at varied control flow and relatively low-latency tasks. A GPU has many execution lanes designed for throughput on similar numerical operations. Neural-network projections expose many independent output rows, making them suitable for GPU work. More lanes do not remove dependencies between generated tokens.")
fig("gpu", "Host orchestration and device-resident computation. Partial sums illustrate cooperative parallel reduction.")
h("In this project")
bullets(["CPU: read and validate files, tokenize, format chat, coordinate sessions, record commands, manage the UI and decode output bytes.",
         "GPU: hold model weights, activations and KV; execute Qwen projections, normalization, attention and vocabulary selection.",
         "Transfers: upload weights during loading. Greedy generation reads back numerical status and a selected token rather than a full vocabulary vector.",
         "Synchronization: the CPU must know when the GPU has finished before reading output or reusing live metadata."])
p("Keeping intermediate tensors on the GPU avoids repeatedly transferring every layer's output. Nevertheless, kernel launches, command encoding, barriers and tiny readbacks can become a bottleneck for a small model. High theoretical GPU FLOPS do not directly predict observed tokens per second.")
note("RTX 3050 does not imply CUDA", "Your NVIDIA GPU supports CUDA and Vulkan, but Infen currently uses wgpu/Vulkan with WGSL compute shaders. It does not have a CUDA backend or Tensor Core kernels. Installing CUDA alone would not rewrite this execution path.")
p("Self-check: why is reading all 151,936 vocabulary scores back to the CPU every step more expensive than returning a single selected token?")

page(15, "Systems / GPU programming", "Vulkan compute without the graphics jargon", "the objects you will encounter in the GPU backend.")
p("Vulkan is an API for commanding a GPU. Infen uses wgpu, a Rust abstraction that selects the Vulkan backend on this path. WGSL is the shader language; a compute shader is a program that performs numerical work rather than drawing pixels.")
table(["Object", "Simple explanation", "Why it matters"], [
    ["Adapter / device", "The discovered GPU / an opened execution context", "Confirm the RTX 3050, not a software adapter."],
    ["Buffer", "Device-visible bytes holding tensors or metadata", "Size, usage and lifetime must match access."],
    ["Pipeline", "A compiled shader entry point and its interface", "Create once; do not recompile every token."],
    ["Bind group", "The buffers attached to the shader's bindings", "Weights, inputs and outputs must be correctly wired."],
    ["Dispatch", "Launch a grid of workgroups", "Grid size must cover rows and obey device limits."],
    ["Barrier", "Coordinate lanes or dependent memory access", "A reduction cannot read partial sums too early."],
], [1.4, 3.0, 2.2])
h("Example: a cooperative dot product")
p("Rather than one lane serially summing a long row, 64 lanes each sum different columns and combine their partial results. Every lane must reach a workgroup barrier consistently. In a final partial tile, inactive rows may need masked work rather than an early return that leaves other lanes waiting.")
p("The current vocabulary-head optimization computes four separate 64-lane rows within one 256-invocation workgroup. It reduces workgroup scheduling overhead without changing those rows' reduction order. This is a specific implementation detail, not a universal optimal GPU setting.")
note("Engineering rule", "Validate binding sizes and dispatch limits, reuse pipelines and bind groups, and do not overwrite metadata while the GPU might still read it. Smaller models can reveal launch overhead that larger matrices hide.")

page(16, "Engineering / architecture", "Separate responsibilities before optimizing", "why Engine, Session, Model and Kernel are different concepts.")
fig("ownership", "Conceptual ownership. Separate sessions own separate mutable state; this does not itself guarantee parallel execution.")
table(["Layer", "Owns the responsibility for…"], [
    ["Loader + config", "Valid file ranges, supported semantics, names, dtypes and shapes"],
    ["Engine", "One-time validated construction; immutable model and tokenizer"],
    ["Session", "A request's cache, scratch, history, stopping and pending token"],
    ["Model + kernels", "Forward graph and its numerical operations"],
    ["CLI/TUI or future API", "Input/output policy, user experience and request transport"],
], [1.5, 5.1])
p("These boundaries make changes testable. A projection kernel should receive dimensions and buffers, not open a checkpoint file. A UI should not implement attention math. A loader should reject an unsupported architecture before allocating large model buffers.")
code('''
    // Rust API sketch; imports and error handling belong around it.
    let engine = Engine::load(model_dir, LoadOptions {
        execution_device: ExecutionDevice::Vulkan {
            adapter_index: Some(0), allow_software: false,
        },
        weight_representation: WeightRepresentation::PackedBf16,
        ..LoadOptions::default()
    })?;
    let mut session = engine.session(SessionOptions::new(
        2048, 64, GenerationConfig::greedy(256)
    ))?;
''', "Actual public Infen type names — an excerpt, not a complete program")
note("A light Rust primer", "Ownership answers who releases a resource. A borrow grants temporary access; &T is shared, &mut T is exclusive. Result<T, Error> represents success or a handled failure. These ideas help prevent dangling buffers and accidental mutable sharing.")

page(17, "Engineering / state", "Sessions, scratch and transactional failure", "how a failed token step can remain recoverable.")
p("Weights are mostly read-only during inference, but sessions change on every step. A session tracks prompt length, emitted tokens, committed cache positions, stopping state and a pending token. Scratch buffers hold temporary normalized rows, attention results and MLP activations. Allocating them once avoids repeated heap work in the hot path.")
h("Emitted is not always consumed")
p("After prefill, the first reply token can be selected without consuming it as a new model input. Infen holds it as pending; the next step consumes it and predicts the following token. Therefore P prompt tokens plus G emitted tokens ordinarily consume P + G − 1 cache positions. This explains an apparent off-by-one without hiding a bug.")
code('''
    candidate_position = committed_length
    compute_all_layers_and_write_candidate_KV()
    validate_status_and_output()
    if everything_succeeded:
        committed_length += consumed_input_tokens
    else:
        keep_previous_visibility_and_pending_token()
''', "Transactional cache idea — deliberately simplified pseudocode")
p("A failure may leave candidate bytes in a device buffer. They must not become visible as valid context. A retry overwrites them. This is similar to committing a database transaction, but it is logical cache visibility rather than durable storage.")
h("Lifetime and cancellation")
bullets(["Keep session scratch independent even if sessions share an Engine.",
         "Only overwrite a reused buffer after its last consumer has finished.",
         "Cancellation is cooperative at safe chunk/step boundaries; an active CPU/GPU operation is not instantly interrupted.",
         "A backend operation lock currently serializes recording, submission and completion on the shared Vulkan model."])
note("Infen connection", "The state machine prevents decode before prefill, tracks why generation finished, and exercises rollback/retry in tests. Independent session objects are not evidence of continuous batching or concurrent GPU serving.")

page(18, "Engineering / measurement", "Latency, throughput and honest benchmarks", "how to read a performance number without misleading yourself.")
table(["Metric", "What it measures", "User-facing interpretation"], [
    ["Load time", "Read, convert/upload weights and create pipelines", "Startup delay, not steady reply speed"],
    ["TTFT", "Time to first visible token, with a clearly defined start", "How long the user waits before output begins"],
    ["Prefill latency", "Model processing of the prompt", "Long prompts can dominate first-token delay"],
    ["Decode tok/s", "Emitted tokens divided by measured decode time", "How quickly the reply continues"],
    ["p50 / p95", "Median / upper-tail sample percentile", "Typical experience / slower requests"],
], [1.35, 3.0, 2.25])
p("TTFT in a real service includes queueing, formatting, tokenization, prefill, token selection and output transport. Infen's benchmark first_token_ms starts after prefill, so it is not a complete end-user TTFT. Its decode rate counts tokens after the first and includes elapsed next_token calls; speculative queued tokens are still counted as emitted output.")
code('''
    decode_rate = emitted_after_first / decode_seconds
    # Example: 63 tokens / 2.214 seconds ≈ 28.46 tok/s
    speedup_percent = (new_rate / old_rate - 1) * 100
''', "Measurement formulas — count the work actually timed")
h("A fair comparison holds the workload fixed")
bullets(["Same checkpoint revision, prompt/token count, output budget, context and weight format.",
         "Release builds, named GPU/driver, warmups and several trials.",
         "No simultaneous compilation, gaming or competing GPU workload; note power and thermal conditions.",
         "Check output IDs as well as timing; separate cold startup from warmed sessions."])
note("Statistics caution", "A p95 computed from seven trials is a rough tail indicator, not a strong production guarantee. A repeatable modest gain is more credible than a huge gain measured against one cold run.")

page(19, "Engineering / optimization", "Optimize bottlenecks, not buzzwords", "a repeatable method for making inference faster safely.")
p("Begin with a simple correct reference, record a baseline, identify the dominant cost, change one thing, re-test correctness, and measure again. This loop is the core of performance engineering. There is no single trick that improves every model, prompt and GPU.")
table(["Likely bottleneck", "Possible intervention", "Possible downside"], [
    ["Memory bandwidth", "Pack weights; improve contiguous access; reuse loaded data", "Unpacking work and quantization error"],
    ["Arithmetic/dependencies", "Parallel rows, independent accumulators, tiled GEMM", "Different rounding or register pressure"],
    ["Launch/control overhead", "Reuse metadata/bind groups; combine useful work", "More complex hazards and validation"],
    ["Transfers/synchronization", "Keep tensors resident; return minimal results", "State and lifetime complexity"],
    ["Allocations", "Persistent scratch and worker pools", "Reserved memory and careful reset needed"],
], [1.35, 3.15, 2.1])
h("Two concepts worth remembering")
p("Arithmetic intensity means computation performed per byte moved. Prefill can reuse one weight across several known token rows, increasing that ratio. Single-token decode often reads many weights for relatively little reuse. The exact bottleneck still depends on kernel design and hardware.")
p("Amdahl's law says optimizing a small fraction of total runtime cannot produce a large overall speedup. If a component occupies 10% of execution time, eliminating its cost entirely improves total speed by at most about 1.11×. Profile before spending days rewriting a small helper.")
note("Infen case study", "Four-row vocabulary workgroups and read-only weight bindings produced a modest local improvement. Keep the scalar/reference paths and tail tests; optimized code must not silently skip rows, overflow indexing or disable numerical checks to look faster.")
p("Self-check: if a change speeds up tokenization but decode occupies almost the entire measured generation time, should you expect a large decode tok/s gain?")

page(20, "Engineering / advanced idea", "Speculative decoding: verify before accepting", "how an engine can sometimes emit several tokens per expensive round.")
p("Ordinary generation performs one model prediction step at a time. Speculative decoding proposes several possible continuation tokens cheaply, then verifies them with the target model. Correct acceptance logic can reduce the number of expensive verification rounds per emitted token. A proposal is not trusted merely because it looks plausible.")
h("Infen's small, understandable version")
p("This repository uses prompt/history n-grams rather than a separate neural draft model. It searches for a repeated recent token pattern and proposes the tokens that followed a previous match. The default matches two-token patterns, proposes up to four tokens and searches a bounded history window.")
code('''
    proposed = find_continuation_in_recent_history()
    verified = target_model_predicts_for_proposed_positions()
    accept_only_the_matching_prefix()
    roll_back_unaccepted_candidate_cache_positions()
    emit_accepted_tokens_and_correct_continuation()
''', "Greedy speculation concept — not the complete acceptance algorithm")
p("A repetitive list can offer many useful proposals. A novel explanation may offer few. Verification also has overhead and can run additional vocabulary projections. Low acceptance means that extra work may outweigh saved rounds. You therefore measure both throughput and acceptance counters.")
table(["Counter", "Why you inspect it"], [
    ["Proposed tokens", "How much speculative work was attempted"],
    ["Accepted tokens", "How much draft work actually became output"],
    ["Verification rounds", "How often the expensive model verified proposals"],
    ["Emitted decode tok/s", "Whether the user actually received output faster"],
], [2.0, 4.6])
note("Scope of correctness", "The implementation is designed for deterministic greedy generation and tests output equivalence. Exact speculative sampling with temperature is a different algorithm; do not claim that it is implemented.")

page(21, "Engineering / verification", "Correctness tests: prove each layer of trust", "why a sensible-looking answer is not enough validation.")
p("A broken engine can produce readable sentences. To find the bug, compare behavior at smaller boundaries: tokenizer IDs, primitive outputs, layer logits, full versus cached generation and state transitions. A trusted scalar reference is slower but simpler to reason about.")
table(["Test level", "Example", "Bug it can expose"], [
    ["File/config", "Wrong dtype, shape, offsets, missing tensor", "Invalid assets interpreted as a supported model"],
    ["Tokenizer/template", "Exact IDs and rendered prefix against fixtures", "Text mapped to wrong embeddings"],
    ["Primitive", "Projection, RMSNorm, RoPE, attention vs reference", "Wrong indexing, math or tail handling"],
    ["Model/state", "Full vs split prefix, reset, failure/retry", "Bad positions or cache visibility"],
    ["End-to-end", "Stable token IDs for an explicit workload", "Integration regression after optimization"],
], [1.4, 3.1, 2.1])
code('''
    error = abs(actual - reference)
    acceptable = error <= atol + rtol * abs(reference)
    # Also require finite numbers and test every relevant element.
''', "Numerical comparison rule — tolerances must have a reason")
p("Floating-point tests normally use an absolute plus relative tolerance, not unconditional bit equality. Tokenizer IDs and format bytes usually require exact equality. Quantized GPU arithmetic should first be compared with a CPU calculation using the same reconstructed weights; separately assess quality versus the original checkpoint.")
h("Adversarial shapes matter")
p("Test odd widths, zero/invalid sizes, final partial tiles, vocabulary shards, long positions, near ties, and NaN/overflow failures. Most real bugs hide in boundaries rather than a neat power-of-two demo matrix.")
note("Existing evidence", "The local notes report 236 regular tests, one pinned-checkpoint tokenizer test and ten explicitly selected RTX 3050 Qwen tests passing. That is not the same as independent full-checkpoint numerical oracle parity, which was not run.")

page(22, "Engineering / quality", "Model quality is different from engine correctness", "how to decide whether a model is useful for your actual task.")
p("Engine correctness asks whether the runtime executes the intended model faithfully. Model quality asks whether that model gives useful, accurate answers. A perfectly implemented small model can still hallucinate. A larger model may improve answers but cost more memory and time; a quantized model may fit but lose task quality.")
h("Build a small, repeatable evaluation set")
bullets(["Use 20–50 representative prompts: short explanations, instruction following, a few factual checks and your intended project tasks.",
         "For coding, run generated code against tests rather than judging only how professional it looks.",
         "Score a simple rubric: correct, complete, follows constraints, admits uncertainty and avoids unacceptable behavior.",
         "Record model revision, template, generation policy, context, precision, latency and failure rate.",
         "Keep a held-out subset; do not tune every prompt until it merely passes your familiar examples."])
table(["Problem", "A possible response", "What it does not do"], [
    ["Wrong role/template", "Fix formatting to match the checkpoint", "Change the learned parameters"],
    ["Missing domain facts", "RAG: retrieve relevant documents into the prompt", "Guarantee truth or expand GPU context for free"],
    ["Task/style mismatch", "Better prompts; possibly fine-tuning or a better model", "Repair a broken tensor kernel"],
    ["Weak reasoning", "Evaluate a more capable model", "Make a 0.6B model equivalent to a much larger one"],
], [1.3, 3.25, 2.05])
p("RAG adds retrieved context; fine-tuning changes weights; inference optimization changes execution. These are separate levers. Your current Infen project contains neither a retrieval pipeline nor a training system.")
note("Sampling matters", "Infen currently implements greedy selection: highest score, with a defined tie rule. Temperature/top-p can be useful in other runtimes, but adding those CLI labels without implementing their semantics would be misleading. Greedy can repeat and is not a factuality guarantee.")

page(23, "Engineering / debugging", "When it fails: diagnose by boundary", "how to investigate symptoms without changing everything at once.")
p("Begin by preserving the exact command, assets, error message and backend identity. Ask which boundary failed: construction, formatting, model math, session state or output. A structured error is useful information; replacing it with a silent fallback makes diagnosis harder.")
table(["Symptom", "First checks", "Avoid this shortcut"], [
    ["Model does not load", "Single vs split checkpoint; config support; tensor names/dtypes; enough RAM", "Renaming one shard to model.safetensors"],
    ["GPU unavailable", "Build feature; devices output; driver; exact adapter", "Calling software Vulkan a hardware benchmark"],
    ["Out of memory", "Weights + KV + scratch; context; other GPU apps; loading RAM peak", "Assuming a small file means a small full runtime"],
    ["Gibberish/repetition", "Tokenizer/template; raw vs chat; logits vs CPU; model capability", "Immediately blaming quantization or temperature"],
    ["Only long prompts fail", "Positions, causal mask, capacity, metadata lifetime, tile tails", "Testing only a five-token prompt"],
    ["GPU slower than expected", "Release build, warmup, transfers, launch overhead, power/thermals", "Quoting theoretical FLOPS as measured speed"],
], [1.25, 3.5, 1.85])
h("Reduce the problem")
p("Try a short fixed prompt, one backend, one session and deterministic greedy output. Compare a small primitive against a reference before inspecting an entire paragraph. If split prefill differs from full prefill, focus on cache positions, masking and chunk boundaries. If every backend produces similar weak text, investigate the model and prompt rather than assuming a GPU bug.")
note("A real example from this folder", "The supplied generate executable ran, but a newer benchmark executable embedded a shader that referred to an undefined sum. Source and executable state had diverged. Rebuilding after completing the two partial sums fixed the parse failure.")
p("Keep useful failed-case fixtures. A regression test that reproduces yesterday's bug is more valuable than a vague comment that the issue was fixed.")

page(24, "Engineering / reproducibility", "Builds, assets and reproducible experiments", "how to know which program and checkpoint you actually tested.")
p("A repository contains source code, not necessarily a current working executable. Cargo compiles Rust, resolves dependencies and builds the selected features. Release mode enables optimization. The optional vulkan feature includes GPU support; merely having a GPU does not enable a CPU-only build.")
code('''
    # PowerShell, from C:\\Users\\ADIDU\\Downloads\\infen
    cargo build --locked --release --features vulkan --bins -j 2
    .\\target\\release\\infen.exe devices
    powershell -NoProfile -ExecutionPolicy Bypass `
      -File .\\tools\\run-gpu.ps1 -Mode Generate

    # Regular tests; hardware-ignored tests are separate.
    cargo test --locked --release --all-targets --all-features -j 2
''', "Existing project commands — run later during the setup walkthrough")
bullets(["Cargo.toml declares the package, dependencies and features. Cargo.lock pins resolved versions; --locked refuses unintended lockfile updates.",
         "rust-toolchain.toml pins the Rust toolchain. The project's Windows notes also require native C++ build tools, a Windows SDK and a Vulkan-capable driver.",
         "A checkpoint revision and verified hashes identify the actual model assets. A model name alone can point to changing files.",
         "target/ is generated build/test output and also contains preserved historical artifacts here. Do not assume every executable is portable or current."])
h("Your experiment manifest")
p("Record command, checkpoint revision, binary/source version, feature flags, GPU and driver, weight format, prompt token count, context, warmups, trials and output IDs. Save raw timing rows, not only a flattering summary. Hash your own changed files if a copied folder has no Git history.")
note("Windows-specific practical tip", "Windows locks a running .exe. A build trying to replace a benchmark executable can fail with access denied. Run named benchmark snapshots and avoid building over an actively running executable.")

page(25, "Production / boundary", "A local engine is not yet an inference server", "what must be added to host the engine behind an API.")
p("Infen can run locally inside a Rust process. A local hosted service additionally needs a network boundary that receives requests and returns responses. This boundary is not the model itself, and it should not own the transformer math.")
fig("serving", "Proposed serving architecture. The API, bounded queue and network transport are not present in the current Infen runtime.")
h("A request handler's responsibilities")
bullets(["Validate supported roles, payload size, requested context and reply budget before expensive allocation.",
         "Use the correct chat template and tokenizer; estimate token-based limits, not only string length.",
         "Obtain an admitted session from a bounded worker/scheduler, rather than spawning unlimited inference work.",
         "Stream output with a protocol such as server-sent events; explain errors and stop reasons consistently.",
         "Propagate timeouts, user cancellation and client disconnects to safe inference boundaries."])
code('''
    POST /v1/chat/completions   # possible future API, not implemented
    {
      "model": "infen-qwen3",
      "messages": [{"role": "user", "content": "Explain VRAM."}],
      "max_tokens": 256,
      "stream": true
    }
''', "Illustrative API design — this endpoint does not currently exist")
note("Start small", "For one laptop, a localhost-only service with one bounded inference worker is a reasonable first serving milestone. OpenAI-shaped JSON alone does not prove complete OpenAI API compatibility.")

page(26, "Production / resource management", "Queues, concurrency and admission control", "why serving many users is a memory and scheduling problem.")
p("A server may accept many network connections while executing only one model request at a time. Async HTTP code prevents waiting clients from blocking the network thread; it does not multiply GPU memory or remove the backend's execution lock.")
h("Admission control is a promise you can keep")
p("Before allocating a request, estimate its cache and scratch requirements and ensure a safety margin remains. If you cannot safely admit it, queue it within a bounded limit or reject it clearly. Creating a session for every waiting user can exhaust VRAM even when only one session runs.")
code('''
    required = estimated_session_KV + scratch + safety_margin
    if active_request_limit_reached or required > available_budget:
        enqueue_with_limit_or_reject()
    else:
        allocate_session_and_schedule()
''', "Illustrative admission control — estimates need actual peak-memory checks")
p("For current 0.6B FP32 KV, two 2048-capacity sessions reserve 2 × 448 MiB of basic cache, not one shared 448 MiB cache. They also need independent scratch. Immutable weights can be shared, but mutable cache isolation must remain intact.")
table(["Technique", "What it buys", "Status here"], [
    ["Bounded serial worker", "Predictable memory and simple isolation", "Possible next serving step"],
    ["Continuous batching", "Mix active requests' steps to improve utilization", "Not implemented"],
    ["Paged KV allocation", "Manage cache in blocks rather than one large reservation", "Not implemented"],
    ["Prefix caching", "Reuse an identical previously processed prompt prefix", "Not implemented across chat turns"],
], [1.8, 3.1, 1.7])
note("Backpressure", "Bound the stream-output buffer too. A slow client must not cause unbounded retained text or stop every other request. Define a timeout/cancellation policy instead of silently accumulating work.")

page(27, "Production / safety", "Security, privacy and observability", "the protections needed before exposing a local model to other people.")
p("Local inference avoids sending prompts to an external model provider by default. It does not automatically make a web endpoint secure, logs private or a model's instructions trustworthy. You must design those boundaries explicitly.")
h("Start with a safe network boundary")
bullets(["Bind to localhost initially. Remote access needs authentication, appropriate TLS/reverse-proxy configuration and firewall rules.",
         "Bound request bytes, prompt tokens, reply tokens, concurrent allocations and queue length. Set timeouts and rate limits.",
         "Do not let requests select arbitrary file paths, upload unchecked checkpoints or change backend flags.",
         "Treat model output as untrusted data. Tool execution, file access and shell commands require separate explicit permissions and validation."])
h("Prompt injection is an application issue")
p("User or retrieved text can ask the model to ignore instructions or imitate role delimiters. The current formatter concatenates raw text to match the pinned template; it is not a security sandbox. Define a special-token policy and application permissions. Do not assume a system message can securely restrict a model that has access to powerful tools.")
table(["Observe", "Why", "Handle carefully"], [
    ["Queue time, TTFT, decode rate", "Understand the user experience", "Use clearly defined timing boundaries"],
    ["Memory, active sessions, OOMs", "Prevent overload", "Include all per-session resources"],
    ["Error/stop reasons and cancellation", "Detect regressions and abuse", "Use structured codes, not leaked internals"],
    ["Artifact/backend identifiers", "Reproduce incidents", "Avoid logging sensitive paths or credentials"],
], [2.15, 2.1, 2.35])
note("Privacy by default", "Do not log raw prompts, replies or KV contents unless necessary and explicitly permitted. Logical cache reset does not mean physical memory was securely erased. Crash dumps and diagnostics can contain private data.")

page(28, "Production / lifecycle", "From prototype to dependable deployment", "a realistic development sequence and what production readiness requires.")
table(["Stage", "Deliverable", "Evidence before moving on"], [
    ["1 — Correct baseline", "A supported checkpoint runs on the reference path", "Validated assets, primitive tests, cached parity"],
    ["2 — Hardware execution", "Exact device selected; tensors stay resident", "Hardware differential and lifecycle tests"],
    ["3 — Measured optimization", "One bottleneck improved without silent changes", "Controlled trials and output/quality checks"],
    ["4 — Packaging", "Repeatable build and documented model/limits", "Clean-machine setup and failure handling"],
    ["5 — Local serving", "Bounded API + one worker + streaming", "Isolation, overload, disconnect and security tests"],
    ["6 — Operational release", "Monitored service with upgrade/rollback plans", "Representative load tests and defined service targets"],
], [1.45, 2.95, 2.2])
p("Define what dependable means for your actual users: for example, a specified context and reply budget, a maximum queue, acceptable first-token delay and an error-rate target on your measured workload. Do not invent a latency promise from one five-token benchmark.")
h("Deployment and upgrade discipline")
bullets(["Pin source/build, dependency lockfile, checkpoint, tokenizer/template and runtime configuration as one compatible release.",
         "Keep model loading out of the request hot path. Readiness should become healthy only after assets, pipelines and required resources are usable.",
         "Test long prompts, burst arrivals, multiple sessions, cancellation, driver/device failures and repeated run/reset cycles.",
         "For upgrades, drain or stop active work safely and retain the previous artifact/configuration for rollback."])
p("Other ecosystems may export graphs to ONNX or use specialized runtimes such as TensorRT or CUDA kernels. These can optimize supported operators but are separate integration projects. Infen's custom Rust/WGSL forward path does not automatically gain their optimizations.")
note("Keep the scope achievable", "A dependable single-user local service is a legitimate milestone. Multi-GPU distributed inference, advanced batching and large-scale autoscaling are later topics—not requirements for understanding or honestly presenting this project.")

page(29, "Your project / evidence", "What your laptop and folder actually demonstrate", "which claims are measured, implemented, proposed or unsupported.")
table(["Claim", "Evidence/status"], [
    ["Local Qwen3-0.6B inference", "Implemented Rust engine, CPU paths and optional native Vulkan execution"],
    ["RTX 3050 6GB execution", "Adapter 0, NVIDIA driver 591.66 in local measurement notes"],
    ["Current recommended weight storage", "Packed BF16; source values preserved; FP32 shader arithmetic"],
    ["Warmed short-prompt decode", "Fixed baseline 27.800 → optimized 28.455 tok/s"],
    ["Representative chat-style decode", "27.062 tok/s, 53-token prompt, context 2048"],
    ["Correctness evidence", "236 regular + 1 tokenizer + 10 hardware tests in the local notes"],
    ["Public API / advanced serving", "Not implemented; production extensions"],
], [2.35, 4.25])
p("The matched short-prompt gain is about 2.4%; prefill p50 dropped from 76.395 to 73.228 ms. The experiment used 64 generated tokens, context/chunk 512, two warmups and seven trials. These are warmed workload-specific results, not a guaranteed service SLA or full-checkpoint quality proof.")
h("Larger-model planning on 32GB RAM / 6GB VRAM")
p("Qwen3-1.7B BF16 and Qwen3-4B-Instruct-2507 Q8 are candidates, not tested upgrades. The official larger assets are sharded; current Engine loading expects one model.safetensors. The 2507 model needs the correct template. Qwen3-8B additionally uses untied embeddings, rejected by the current config validator. Loading large F32 host copies and fitting per-request KV still need checks.")
note("Do not overstate", "No CUDA/Tensor Core implementation, HTTP endpoint, CPU/GPU offloading, GGUF loading or validated 4B performance has been added. 32GB RAM makes 4B investigation more practical, not guaranteed under every loading/setup condition.", warning=True)
p("Evidence lives in docs/rtx3050-optimization-results.md and its named target/ logs. Source-grounded boundaries live in engine.rs, config.rs, tokenizer/chat.rs, session.rs and backend/vulkan/.")

page(30, "Your project / preparation", "A practical learning and presentation plan", "how to turn a downloaded repository into work you can genuinely explain.")
h("Four study milestones")
table(["Milestone", "Small task", "What you should be able to explain"], [
    ["A — Trace the data", "Sketch one prompt-to-token-to-text loop", "Model vs engine; prefill vs decode; stop reasons"],
    ["B — Reason about memory", "Calculate 2048/4096 FP32 KV; run the toy projection", "Weights vs cache vs scratch; why Q4 is not free"],
    ["C — Read and verify", "Find public Engine/Session APIs; inspect one kernel test", "Ownership, dimensions, reference comparisons"],
    ["D — Measure one change", "Save a controlled before/after experiment", "Real gain, variance, correctness and limitations"],
], [1.4, 2.75, 2.45])
h("An honest project narrative")
p("“I started from an existing Rust Qwen3 inference repository. I studied the token-to-output pipeline, reproduced local execution on an RTX 3050, and evaluated its memory, correctness and performance. The work I can demonstrate is [your actual tested adaptation or analysis]. The current scope is a local runtime; API serving and larger-model support are future work.”")
p("Only include contributions you performed and understand. Credit the original repository/author where known, follow its license and your institution's rules, and disclose assistance where required. A downloaded implementation is not evidence that you independently designed every component.")
h("Demonstrate, do not bluff")
bullets(["Show exact device selection and a short generation, then explain each pipeline stage.",
         "Show one memory calculation and one real before/after timing table, including conditions.",
         "Walk through one numerical test and explain why it catches a specific bug.",
         "State a limitation and a concrete next step instead of promising a production-ready platform."])
note("Avoid unsupported claims", "Say 'runs Qwen3 inference locally through Vulkan,' not 'I trained Qwen,' 'all models work,' or 'this uses CUDA because the GPU is NVIDIA.' Your explanation is stronger when boundaries are precise.")

page(31, "Readiness / check yourself", "Ten questions you should now answer", "whether you are ready for the folder and architecture walkthrough.")
p("Try answering before reading the brief explanations. If you can explain most of these without memorizing the wording, you have the right foundation for tracing the Rust implementation.")
table(["Question", "Brief answer / reasoning"], [
    ["1. Why not load weights every token?", "File reading, conversion, upload and pipeline setup are expensive. Construct the Engine once and reuse it."],
    ["2. Does 28 tok/s measure training?", "No. It is warmed output generation throughput on a specified inference workload."],
    ["3. Why can prompt tiles run together?", "Prompt IDs are known, so several rows reuse weights; causal masking still forbids future context."],
    ["4. Why is ordinary decode sequential?", "The next model input is the token just selected. Unknown future tokens have dependencies."],
    ["5. What does doubling context change?", "Basic reserved KV doubles. Parameters do not change; longer used context also increases attention work."],
    ["6. What does 64-weight Infen Q4 cost?", "Two 32-weight blocks × 20 bytes = 40 bytes, excluding additional alignment."],
    ["7. Does BF16 storage mean BF16 math?", "Not here. The shader reconstructs f32 values and accumulates in f32; KV remains f32."],
    ["8. Why return just a greedy token?", "A token ID is four bytes; 151,936 f32 logits are 607,744 bytes, before status/metadata."],
    ["9. Why commit cache only after success?", "Otherwise failed partial-layer results become visible as valid context and poison retries."],
    ["10. Is the chat app an API server?", "No. Network validation, bounded scheduling, streaming transport and operational safeguards are additional layers."],
], [2.55, 4.05])
h("One final verbal exercise")
p("Explain this in 60 seconds: “Text is formatted and tokenized; a loaded model prefills the prompt; the final position predicts a token; a session streams it, then consumes it to predict the next token while reusing KV; the CPU coordinates and the GPU runs the numerical graph; correctness, memory limits and measurements constrain optimizations.”")
note("Ready for the next stage?", "You should now be able to distinguish model, checkpoint, engine, session, cache, kernel and server. If not, reread sections 3, 4, 9, 10 and 16 before tackling the source tree.")

page(32, "Reference / next stage", "Cheat sheet and next reading", "where to look when the detailed Infen walkthrough begins.")
table(["Word", "Keep this meaning"], [
    ["Logits / argmax", "Vocabulary scores / selecting the largest score; softmax is unnecessary for greedy ordering"],
    ["GEMV / GEMM", "Matrix-vector / matrix-matrix projection work"],
    ["GQA / RoPE", "Shared KV heads / position-dependent rotation of Q and K"],
    ["Scratch / KV", "Temporary working buffers / per-layer stored keys and values"],
    ["TTFT / throughput", "Delay before first output / work completed per unit time"],
    ["Admission / backpressure", "Decide whether work fits / bound how fast producers outrun consumers"],
    ["Checkpoint shard / GPU shard", "Split model files / partitioned device buffer; different boundaries"],
], [2.0, 4.6])
h("Next: walk the folder in responsibility order")
p("Start with README.md and WINDOWS-SETUP.md. Follow src/lib.rs → engine.rs → tokenizer/ → session.rs → model/ and kernel/ → backend/vulkan/. Then inspect config/tensor/loader contracts, tests, benchmark tools and documented decisions. checkpoints/ holds external assets; target/ contains generated and preserved artifacts; docs/ and report/ explain design/history. We will examine individual files in the next guide, not pretend this overview is that complete tour.")
h("Primary sources used for this learning edition")
bullets(["Local: docs/design/01-system-design.md; docs/design/05-api-and-state.md; README.md; src/engine.rs; src/session.rs; src/config.rs; src/packed.rs; src/tokenizer/chat.rs; src/backend/vulkan/; src/bin/infen_bench.rs.",
         "Local measured evidence: docs/rtx3050-optimization-results.md and its linked target/ logs.",
         "Qwen checkpoint/config/model cards: huggingface.co/Qwen/Qwen3-0.6B and huggingface.co/Qwen/Qwen3-4B-Instruct-2507.",
         "Safetensors format: github.com/huggingface/safetensors. WGSL language: w3.org/TR/WGSL/. wgpu API: docs.rs/wgpu/26.0.1/wgpu/.",
         "Rust ownership/error handling: doc.rust-lang.org/book/. Transformer background: arxiv.org/abs/1706.03762."])
note("Evidence labels remain important", "Some older design documents describe planned or historical behavior. Prefer the current source and recent hardware notes for claims about what this copied folder actually does.")

doc.save(OUT / "Infen-Inference-Engineering-Foundations.docx")
text = "\n".join(para.text for para in doc.paragraphs)
for t in doc.tables:
    text += "\n" + "\n".join(" | ".join(c.text for c in row.cells) for row in t.rows)
(OUT / "_source" / "guide-extracted-text.txt").write_text(text, encoding="utf-8")
(OUT / "_source" / "expected-sections.txt").write_text("\n".join(f"{n:02d} {title}" for n, title in page_titles), encoding="utf-8")
print(f"Created: {OUT / 'Infen-Inference-Engineering-Foundations.docx'}")
print(f"Designed pages: 32; approximate words: {len(re.findall(r'\S+', text))}; diagrams: {len(list(ASSETS.glob('*.png')))}")
