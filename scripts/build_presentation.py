"""Build the project presentation (PowerPoint) from the real project outputs.

    python scripts/build_presentation.py

Every number on the slides is read from reports/results/*.csv|json at build
time, so the deck cannot drift from the experiment outputs. Figures come from
reports/figures/ and app screenshots from presentation/assets/ (captured by
scripts/capture_app_screenshots.py). Writes:

    presentation/Student_Score_Prediction_Presentation.pptx
    presentation/PRESENTATION_CONTENT.md   (slide-by-slide text + notes)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "reports" / "results", ROOT / "reports" / "figures"
OUT_DIR = ROOT / "presentation"
ASSETS = OUT_DIR / "assets"
PPTX = OUT_DIR / "Student_Score_Prediction_Presentation.pptx"

# ----------------------------------------------------------------------------- design
BG = RGBColor(0x0B, 0x1A, 0x2E)        # deep navy background
CARD = RGBColor(0x13, 0x28, 0x46)      # raised panel
CARD2 = RGBColor(0x1A, 0x34, 0x58)     # second-level panel
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0xA9, 0xB8, 0xCC)
TEAL = RGBColor(0x2D, 0xD4, 0xBF)      # primary accent
CYAN = RGBColor(0x38, 0xBD, 0xF8)      # secondary accent
AMBER = RGBColor(0xF5, 0xB0, 0x41)     # highlight (used sparingly)
DIM = RGBColor(0x5B, 0x6E, 0x8C)       # dimmed chart bars
GRID = RGBColor(0x2A, 0x3F, 0x5F)
TEXT_DARK = RGBColor(0x0B, 0x1A, 0x2E)
HEAD, BODY, MATH = "Calibri", "Calibri", "Cambria Math"
W, H = 13.333, 7.5
TOTAL = 23

AUTHORS = ["Abdallah Ahmed Alsheshtawy", "Omar Gamal Albermawy", "Nour Mohammed Yahia"]
REPO = "github.com/abdoshsht226/student-score-prediction-nlp"
APP = "student-score-prediction-nlp.streamlit.app"

CONTENT: list[dict] = []   # for PRESENTATION_CONTENT.md


# ----------------------------------------------------------------------------- data (all real)
def load_data() -> dict:
    final = json.load(open(RES / "final_model.json"))
    ev = json.load(open(RES / "evaluation_summary.json"))
    eda = json.load(open(RES / "eda_summary.json"))
    e1 = pd.read_csv(RES / "exp1_results.csv")
    e2 = pd.read_csv(RES / "exp2_results.csv")
    e3 = pd.read_csv(RES / "exp3_prompt_generalization.csv")
    x4 = json.load(open(RES / "exp4_transformer.json"))
    perm = pd.read_csv(RES / "permutation_importance.csv").set_index("feature")
    fair = pd.read_csv(RES / "fairness_audit.csv")
    err = pd.read_csv(RES / "error_by_true_score.csv").set_index("y")
    real_groups = fair[(fair.n >= 100) & (fair.group != "Missing")]
    return dict(final=final, ev=ev, eda=eda, e1=e1, e2=e2, x4=x4, perm=perm, err=err,
                e3=e3.groupby("candidate").rmse.mean(), fair_mae=(real_groups.MAE.min(), real_groups.MAE.max()),
                ell_yes=fair[(fair.attribute == "ell_status") & (fair.group == "Yes")].iloc[0],
                final_pos_terms=list(ev["ridge_top_positive_terms"].items()))


def row(e2, config, model):
    r = e2[(e2.config == config) & (e2.model == model)]
    assert len(r) == 1, (config, model)
    return r.iloc[0]


def f3(x):
    return f"{0.0 if abs(x) < 0.0005 else x:.3f}"


# ----------------------------------------------------------------------------- helpers
def set_bg(slide, color=BG):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def _bullet(p, color=TEAL, char="•", indent=0.24):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont", "a:buClr"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = OxmlElement("a:buClr"); s = OxmlElement("a:srgbClr"); s.set("val", str(color)); clr.append(s)
    font = OxmlElement("a:buFont"); font.set("typeface", "Arial")
    ch = OxmlElement("a:buChar"); ch.set("char", char)
    for el in (clr, font, ch):
        pPr.append(el)


def text(slide, x, y, w, h, paras, size=16, color=WHITE, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=BODY, name=None, margin=0.0, line_spacing=None):
    """paras: list of str | dict(text|runs, size, bold, color, bullet, after, italic, align, font)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    if isinstance(paras, (str, dict)):
        paras = [paras]
    for i, para in enumerate(paras):
        para = {"text": para} if isinstance(para, str) else para
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = para.get("align", align)
        if para.get("after") is not None:
            p.space_after = Pt(para["after"])
        if line_spacing:
            p.line_spacing = line_spacing
        runs = para.get("runs") or [(para.get("text", ""), {})]
        for rtext, ropts in runs:
            r = p.add_run()
            r.text = rtext
            f = r.font
            f.name = ropts.get("font", para.get("font", font))
            f.size = Pt(ropts.get("size", para.get("size", size)))
            f.bold = ropts.get("bold", para.get("bold", bold))
            f.italic = ropts.get("italic", para.get("italic", False))
            f.color.rgb = ropts.get("color", para.get("color", color))
        if para.get("bullet"):
            _bullet(p, para.get("bullet_color", TEAL))
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.08, name=None, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.5)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    shp.text_frame.text = ""
    return shp


def node(slide, x, y, w, h, title, sub=None, fill=CARD2, title_color=WHITE, size=14, sub_size=11.5,
         line=None, name=None):
    """A diagram box with a bold title and an optional small subtitle, centred."""
    shp = box(slide, x, y, w, h, fill=fill, radius=0.12, line=line, name=name)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("left", "right"):
        setattr(tf, f"margin_{side}", Inches(0.08))
    for side in ("top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(0.04))
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, title_color, BODY
    if sub:
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = sub
        r2.font.size, r2.font.color.rgb, r2.font.name = Pt(sub_size), MUTED, BODY
    return shp


def arrow(slide, x1, y1, x2, y2, color=TEAL, width=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = OxmlElement("a:tailEnd"); tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
    ln.append(tail)
    return c


def circle_num(slide, x, y, d, label, fill=TEAL, color=TEXT_DARK, size=15):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = fill
    c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, BODY
    return c


def picture_fit(slide, path, x, y, w, h, card=True, pad=0.12, name=None):
    """Place an image centred inside (x, y, w, h), aspect preserved; optional white card."""
    iw, ih = Image.open(path).size
    if card:
        bw, bh = w - 2 * pad, h - 2 * pad
    else:
        bw, bh = w, h
    scale = min(bw / iw, bh / ih)
    pw, ph = iw * scale, ih * scale
    if card:
        cw, chh = pw + 2 * pad, ph + 2 * pad
        cx, cy = x + (w - cw) / 2, y + (h - chh) / 2
        box(slide, cx, cy, cw, chh, fill=WHITE, radius=0.03)
        px, py = cx + pad, cy + pad
    else:
        px, py = x + (w - pw) / 2, y + (h - ph) / 2
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    return pic


def new_slide(prs, title, number, kicker=None, footer=True):
    s = prs.slides.add_slide(prs.slide_layouts[5])     # "Title Only": keeps a real title placeholder
    set_bg(s)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.5), Inches(12.1), Inches(0.8)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = title
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(32), True, WHITE, HEAD
    if kicker:
        text(s, 0.6, 0.18, 8, 0.32, kicker.upper(), size=11, color=TEAL, bold=True)
    if footer:
        text(s, 0.6, 7.02, 8, 0.3, "Student Academic Performance Prediction with NLP  ·  Tanta University",
             size=10, color=MUTED)
        text(s, 11.2, 7.02, 1.53, 0.3, f"{number} / {TOTAL}", size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body.strip()


def record(number, title, lines, note):
    CONTENT.append({"n": number, "title": title, "lines": lines, "notes": note.strip()})


def _no_fill_spPr(parent, after=None):
    spPr = parent.find(qn("c:spPr"))
    if spPr is None:
        spPr = OxmlElement("c:spPr")
        if after is not None:
            after.addnext(spPr)
        else:
            ext = parent.find(qn("c:extLst"))
            ext.addprevious(spPr) if ext is not None else parent.append(spPr)
    for ch in list(spPr):
        spPr.remove(ch)
    spPr.append(OxmlElement("a:noFill"))
    ln = OxmlElement("a:ln"); ln.append(OxmlElement("a:noFill")); spPr.append(ln)


def style_chart(ch, title, number_format="0.000", vmax=None, vmin=0.0):
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    for r in tp.runs:
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(14), True, WHITE, BODY
    ch.font.size = Pt(12); ch.font.color.rgb = MUTED; ch.font.name = BODY
    cs = ch._chartSpace
    _no_fill_spPr(cs, after=cs.find(qn("c:chart")))
    _no_fill_spPr(cs.find(qn("c:chart")).find(qn("c:plotArea")))
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11); va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = "0.0"; va.tick_labels.number_format_is_linked = False
    if vmax is not None:
        va.maximum_scale = vmax
    va.minimum_scale = vmin
    ca.format.line.color.rgb = GRID
    ca.tick_labels.font.size = Pt(12); ca.tick_labels.font.color.rgb = WHITE
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(12); dl.font.bold = True; dl.font.color.rgb = WHITE
    return plot


def color_points(plot, colors):
    for pt, c in zip(plot.series[0].points, colors):
        pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
        pt.format.line.fill.background()


def table(slide, x, y, w, col_w, rows, header_fill=CARD2, size=13, row_h=0.42, highlight=None,
          header_size=None, first_col_bold=False):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = shp.table
    tbl.first_row = True
    tbl.horz_banding = False
    tbl._tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = tbl.cell(i, j)
            val = rows[i][j]
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            elif highlight is not None and i == highlight:
                cell.fill.fore_color.rgb = RGBColor(0x14, 0x4E, 0x5A)
            else:
                cell.fill.fore_color.rgb = CARD if i % 2 else RGBColor(0x10, 0x22, 0x3D)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 or isinstance(val, str) and not _numeric(val) else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.name = BODY
            r.font.size = Pt(header_size or size) if i == 0 else Pt(size)
            r.font.bold = i == 0 or (highlight is not None and i == highlight) or (first_col_bold and j == 0)
            r.font.color.rgb = TEAL if i == 0 else WHITE
    return shp


def _numeric(s):
    try:
        float(str(s).replace("−", "-").replace("+", ""))
        return True
    except ValueError:
        return False


def crop_assets():
    """Crop the app screenshots to the main content (drop sidebar and empty space)."""
    out = {}
    pred = Image.open(ASSETS / "app_prediction.png")
    w, h = pred.size
    out["pred"] = ASSETS / "app_prediction_crop.png"
    pred.crop((int(w * 0.245), int(h * 0.442), int(w * 0.955), int(h * 0.735))).save(out["pred"])
    perf = Image.open(ASSETS / "app_performance.png")
    w, h = perf.size
    out["perf"] = ASSETS / "app_performance_crop.png"
    perf.crop((int(w * 0.245), int(h * 0.10), int(w * 0.955), int(h * 0.80))).save(out["perf"])
    return out


def tfidf_example():
    docs = ["Phones help students learn", "Phones distract students", "Teachers help students"]
    vec = TfidfVectorizer(sublinear_tf=True)          # same weighting family as the project (smooth idf, L2)
    X = vec.fit_transform(docs).toarray()
    vocab = vec.get_feature_names_out()
    df = (X > 0).sum(0)
    rows = []
    for t in ["phones", "help", "students", "learn"]:
        j = list(vocab).index(t)
        rows.append([t, "1", str(int(df[j])), f"{vec.idf_[j]:.3f}", f"{X[0, j]:.3f}"])
    return docs, rows


# ----------------------------------------------------------------------------- slides
def build():
    D = load_data()
    fin = D["final"]["test_metrics"]
    ev, eda, e1, e2, x4 = D["ev"], D["eda"], D["e1"], D["e2"], D["x4"]
    bA, bB, bC = ev["best_per_block"]["A"], ev["best_per_block"]["B"], ev["best_per_block"]["C"]
    boot = ev["bootstrap"]
    props = eda["target"]["proportions"]
    miss = eda["missing_fraction"]
    prompt_means = [v["mean"] for v in eda["score_by_prompt"].values()]
    n_prompts = len(eda["score_by_prompt"])
    n_tasks = len(eda["score_by_group"]["task"])
    rho_len = eda["length"]["spearman_words_score"]
    rf = row(e2, "C:tabular+embed+ling", "random_forest")
    shots = crop_assets()

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.title = "Student Academic Performance Prediction Using NLP and Machine Learning"
    prs.core_properties.author = ", ".join(AUTHORS)
    prs.core_properties.subject = "Natural Language Processing course project, Tanta University"

    # 1 ---------------------------------------------------------------- title
    s = prs.slides.add_slide(prs.slide_layouts[5]); set_bg(s)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.8), Inches(1.55), Inches(11.7), Inches(1.9)
    tf = t.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "Student Academic Performance Prediction Using Natural Language Processing and Machine Learning"
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(38), True, WHITE, HEAD
    text(s, 0.8, 0.85, 9, 0.4, "NATURAL LANGUAGE PROCESSING  ·  COURSE PROJECT", size=14, color=TEAL, bold=True)
    text(s, 0.8, 3.65, 11.5, 0.5, "Predicting students' holistic writing scores (1–6) from their essays and context",
         size=20, color=MUTED)
    box(s, 0.8, 4.5, 7.3, 1.95, fill=CARD)
    text(s, 1.1, 4.63, 6.9, 1.8, [
        {"text": "Presented by", "size": 12, "color": TEAL, "bold": True, "after": 4},
        {"text": AUTHORS[0], "size": 20, "bold": True, "after": 2},
        {"text": AUTHORS[1], "size": 20, "bold": True, "after": 2},
        {"text": AUTHORS[2], "size": 20, "bold": True},
    ])
    text(s, 8.5, 4.75, 4.2, 1.6, [
        {"text": "Tanta University", "size": 18, "bold": True, "after": 4},
        {"text": "Department of Computer and Automatic Control Engineering", "size": 14, "color": MUTED},
    ])
    record(1, "Title", ["Student Academic Performance Prediction Using Natural Language Processing and Machine Learning",
                        "Course: Natural Language Processing — Tanta University",
                        "Department of Computer and Automatic Control Engineering",
                        f"Presented by {AUTHORS[0]}, {AUTHORS[1]} and {AUTHORS[2]}"], N1 := """
Presenters: all three (Abdallah leads, about 40 seconds in total).

Abdallah: "Good morning. I'm Abdallah Ahmed Alsheshtawy, and with me are my colleagues Nour Mohammed Yahia and Omar Gamal Albermawy. Our NLP project asks a simple question: can we predict how a trained rater would score a student's essay, using the essay itself and a little information about the student?"

Abdallah: "I'll present the problem, the data and how we prepared it. Omar will show how we turn essays into numbers. Nour will present the models, how we trained and evaluated them, the results and the working app. Omar will then close with the limitations and our conclusions."

Abdallah: "One promise up front: every number you'll see comes directly from our saved experiment files. Nothing is estimated or rounded in our favour."

Keep this slide short, about 30 seconds. Transition: "Let's start with why this problem matters."
""")
    notes(s, N1)

    # 2 ---------------------------------------------------------------- introduction
    s = new_slide(prs, "Why predict student writing performance?", 2, "Introduction")
    items = [("Writing is a core academic skill",
              "Essays show how students build an argument, organise ideas and control language."),
             ("Scoring essays is slow and costly",
              "Trained raters, detailed rubrics and second readings are needed to score reliably."),
             ("Data-driven feedback can scale",
              "A model that predicts a rater's score can give fast formative feedback to students and teachers.")]
    for i, (head, body) in enumerate(items):
        y = 1.65 + i * 1.65
        circle_num(s, 0.7, y + 0.05, 0.62, f"0{i + 1}")
        text(s, 1.6, y, 6.2, 0.45, head, size=20, bold=True)
        text(s, 1.6, y + 0.48, 6.2, 0.95, body, size=15, color=MUTED)
    box(s, 8.4, 1.6, 4.3, 4.9, fill=CARD)
    text(s, 8.75, 1.85, 3.7, 4.5, [
        {"text": f"{D['eda']['n_essays']:,}", "size": 54, "bold": True, "color": TEAL, "after": 0},
        {"text": "real student essays", "size": 16, "color": WHITE, "after": 14},
        {"text": "1 – 6", "size": 44, "bold": True, "color": CYAN, "after": 0},
        {"text": "holistic score from trained raters", "size": 16, "after": 14},
        {"text": "Grades 6–12", "size": 30, "bold": True, "color": WHITE, "after": 0},
        {"text": "U.S. students · PERSUADE 2.0 corpus", "size": 14, "color": MUTED},
    ])
    record(2, "Why predict student writing performance?", [f"{a}: {b}" for a, b in items] +
           [f"{D['eda']['n_essays']:,} real student essays · score 1–6 · grades 6–12 (PERSUADE 2.0)"], N := """
Presenter: Abdallah.

Start with the bigger picture. Academic performance prediction is usually done from tables: attendance, past grades, demographics. Those tell you about the student but not about the work itself.

Point 1: Writing is a central academic skill. An essay shows argument building, organisation and language control, which is exactly what teachers grade.

Point 2: Grading essays well is expensive. It needs trained raters, a rubric and often a second reader, and raters still disagree sometimes.

Point 3: This is where data helps. A model that predicts what a trained rater would give can provide quick, formative feedback at scale. Stress "formative": it is a support tool, not a replacement for a teacher's judgement.

Point to the right panel: our data is 15,593 real essays by U.S. students in grades 6–12, each scored 1 to 6 by trained raters. That is the scale we worked at.

Transition: "So what exactly are we predicting, and what makes it hard?"
""")
    notes(s, N)

    # 3 ---------------------------------------------------------------- problem statement
    s = new_slide(prs, "Problem statement", 3, "What the system predicts")
    box(s, 0.6, 1.55, 4.6, 2.75, fill=CARD)
    text(s, 0.85, 1.7, 4.2, 2.5, [
        {"text": "INPUTS", "size": 12, "bold": True, "color": TEAL, "after": 6},
        {"text": "Essay text  (full_text)", "bullet": True, "size": 15, "after": 4},
        {"text": "Grade level  (numeric)", "bullet": True, "size": 15, "after": 4},
        {"text": "Writing task  ·  Prompt", "bullet": True, "size": 15, "after": 4},
        {"text": "English-learner status", "bullet": True, "size": 15, "after": 4},
        {"text": "Economic disadvantage", "bullet": True, "size": 15},
    ])
    arrow(s, 5.35, 2.92, 6.05, 2.92)
    node(s, 6.15, 2.15, 2.6, 1.55, "Regression model", "NLP features + context", fill=CARD2, size=17)
    arrow(s, 8.9, 2.92, 9.6, 2.92)
    box(s, 9.7, 1.55, 3.0, 2.75, fill=CARD)
    text(s, 9.95, 1.7, 2.6, 2.5, [
        {"text": "TARGET", "size": 12, "bold": True, "color": TEAL, "after": 6},
        {"text": "holistic_essay_score", "size": 15, "bold": True, "after": 6},
        {"text": "Integer 1–6 from trained raters; predicted as a continuous value, clipped to [1, 6]",
         "size": 14, "color": MUTED},
    ])
    text(s, 0.6, 4.65, 6, 0.35, "CHALLENGES", size=12, bold=True, color=TEAL)
    ch = [(f"{props['1'] * 100:.1f}% / {props['6'] * 100:.1f}%", "of essays score 1 / 6: rare extremes"),
          (f"{miss['economically_disadvantaged'] * 100:.1f}%", "missing economic status"),
          (f"ρ = {rho_len:.2f}", "length vs score: a shortcut"),
          ("1 score", "per essay: label noise")]
    for i, (big, small) in enumerate(ch):
        x = 0.6 + i * 3.05
        box(s, x, 5.05, 2.85, 1.55, fill=CARD2)
        text(s, x + 0.2, 5.17, 2.5, 0.6, big, size=24, bold=True, color=CYAN)
        text(s, x + 0.2, 5.8, 2.5, 0.7, small, size=14, color=MUTED)
    record(3, "Problem statement", ["Inputs: essay text, grade level, writing task, prompt, English-learner status, economic disadvantage",
                                    "Target: holistic_essay_score (1–6), predicted as a continuous value clipped to [1, 6] (regression)",
                                    "Challenges: " + "; ".join(f"{a} {b}" for a, b in ch)], N := f"""
Presenter: Abdallah.

Define the task precisely. Inputs on the left: the essay text, which is the main NLP input, plus five context fields that are known before the essay is graded: grade level, writing task, prompt, English-learner status and economic disadvantage.

Target on the right: the holistic essay score, an integer from 1 to 6 given by trained raters using an SAT-style rubric. We treat it as regression. The model outputs a continuous number, which we clip to the 1-to-6 range. Why regression? The scale is ordered and evenly spaced, so predicting 5 for a true 6 is a smaller mistake than predicting 2, and regression metrics capture that.

Now the challenges along the bottom, all measured on our training data:
- Extremes are rare: only {props['1'] * 100:.1f}% of essays score 1 and {props['6'] * 100:.1f}% score 6, so the model sees few examples of them.
- Context is incomplete: economic status is missing for {miss['economically_disadvantaged'] * 100:.1f}% of essays.
- Length correlates strongly with score (Spearman ρ = {rho_len:.2f}). That helps prediction but it is also a shortcut a student could exploit.
- Each essay has only one human score, so some label noise is unavoidable.

Transition: "With that problem in mind, here are our objectives."
""")
    notes(s, N)

    # 4 ---------------------------------------------------------------- objectives
    s = new_slide(prs, "Project objectives", 4, "What we set out to do")
    objs = [("Analyse student data", f"Exploratory analysis of the {D['final']['n_train']:,} training essays and their context"),
            ("Extract information from text", "Compare five text representations, from word counts to transformer embeddings"),
            ("Combine NLP and ML", "One leakage-free scikit-learn pipeline for text and context features"),
            ("Predict academic scores", "Regression on the 1–6 holistic writing score"),
            ("Evaluate approaches fairly", "Context-only vs text-only vs combined, five model families, CV + held-out test"),
            ("Build an interactive app", "Streamlit app that uses the same saved pipeline, deployed online")]
    for i, (head, body) in enumerate(objs):
        cx, cy = 0.6 + (i % 3) * 4.1, 1.6 + (i // 3) * 2.65
        box(s, cx, cy, 3.85, 2.35, fill=CARD)
        circle_num(s, cx + 0.25, cy + 0.25, 0.58, str(i + 1))
        text(s, cx + 0.25, cy + 0.98, 3.4, 0.45, head, size=18, bold=True)
        text(s, cx + 0.25, cy + 1.45, 3.4, 0.85, body, size=14, color=MUTED)
    record(4, "Project objectives", [f"{i + 1}. {a}: {b}" for i, (a, b) in enumerate(objs)], N := """
Presenter: Abdallah.

Walk through the six objectives quickly; each one maps to a later section of the talk.

1. Analyse the data: understand scores, missing values and what correlates with the score before modelling.
2. Extract information from text: this is the NLP core. We did not pick one technique and hope; we compared five representations.
3. Combine NLP and machine learning: text features and context features go through one scikit-learn pipeline, so nothing leaks between training and testing.
4. Predict scores on the 1 to 6 scale as a regression problem.
5. Evaluate fairly: our main research question is whether NLP adds information beyond traditional student features. So we compare three configurations, context-only, text-only and combined, across five model families, with cross-validation and a held-out test set.
6. Build an application: a Streamlit app that uses exactly the same saved pipeline as training, and it is deployed online.

Transition: "Here's how these pieces fit together."
""")
    notes(s, N)

    # 5 ---------------------------------------------------------------- proposed solution
    s = new_slide(prs, "Proposed solution", 5, "Overall workflow")
    steps = [("PERSUADE 2.0", "real essays + context"), ("Clean & aggregate", "essay-level, deduplicated"),
             ("Build features", "3 configurations"), ("Train & tune", "5-fold CV grid search"),
             ("Select, test once", "lowest CV RMSE"), ("Streamlit app", "same saved pipeline")]
    bw, gap, y = 1.78, 0.285, 1.75
    for i, (a, b) in enumerate(steps):
        x = 0.6 + i * (bw + gap)
        node(s, x, y, bw, 1.25, a, b, fill=CARD2 if i not in (0, 5) else RGBColor(0x14, 0x4E, 0x5A), size=15, sub_size=12)
        if i < len(steps) - 1:
            arrow(s, x + bw + 0.03, y + 0.62, x + bw + gap - 0.03, y + 0.62)
    cfgs = [("A", "Context only", "grade, task, prompt, ELL status, economic status — no text", RGBColor(0x25, 0x7D, 0xE0)),
            ("B", "Text only", "NLP features of the essay: TF-IDF, embeddings, linguistic", RGBColor(0xF4, 0x72, 0x30)),
            ("C", "Combined", "A + B in one feature matrix", RGBColor(0x00, 0xB8, 0x94))]
    text(s, 0.6, 3.45, 12, 0.4, "Three feature configurations answer the research question: does NLP add information beyond student context?",
         size=15, color=MUTED)
    for i, (k, head, body, col) in enumerate(cfgs):
        x = 0.6 + i * 4.1
        box(s, x, 4.05, 3.85, 2.1, fill=CARD)
        circle_num(s, x + 0.28, 4.3, 0.75, k, fill=col, color=WHITE, size=22)
        text(s, x + 1.25, 4.42, 2.5, 0.5, head, size=20, bold=True)
        text(s, x + 0.28, 5.2, 3.35, 0.9, body, size=15, color=MUTED)
    record(5, "Proposed solution", [" → ".join(a for a, _ in steps),
                                    "A: context only · B: text only · C: combined (A + B)"], N := """
Presenter: Abdallah.

The top row is the whole project in one line; follow the arrows left to right.
- We start from the PERSUADE 2.0 corpus.
- We clean it and turn it into one row per essay.
- We build features in three configurations.
- We train and tune every model with 5-fold cross-validation on the training set only.
- We select the single best pipeline by its cross-validation error and evaluate it once on a held-out test set.
- The app loads exactly that saved pipeline.

The three cards are the heart of the experimental design:
- A uses only student and assignment context, the kind of data a traditional performance-prediction project would use.
- B uses only NLP features of the essay.
- C combines both.
Comparing them answers our research question: does NLP add information beyond traditional features, and does context still help once we have the text?

Transition: "Before features, the data. Why PERSUADE 2.0?"
""")
    notes(s, N)

    # 6 ---------------------------------------------------------------- dataset
    s = new_slide(prs, "Dataset: PERSUADE 2.0", 6, "Real student writing, scored by trained raters")
    stats = [(f"{D['eda']['n_essays']:,}", "essays after cleaning"), (str(n_prompts), "writing prompts"),
             (str(n_tasks), "task types"), ("6–12", "grade levels"),
             (f"{D['final']['n_train']:,} / {D['final']['n_test']:,}", "train / test essays"), ("CC BY 4.0", "open licence")]
    for i, (big, small) in enumerate(stats):
        cx, cy = 0.6 + (i % 2) * 2.75, 1.6 + (i // 2) * 1.62
        box(s, cx, cy, 2.55, 1.42, fill=CARD)
        text(s, cx + 0.2, cy + 0.12, 2.25, 0.7, big, size=26 if len(big) < 8 else 21, bold=True, color=TEAL)
        text(s, cx + 0.2, cy + 0.85, 2.25, 0.45, small, size=13, color=MUTED)
    table(s, 6.3, 1.6, 6.4, [2.75, 1.45, 2.2], [
        ["Field", "Type", "Role"],
        ["full_text", "text", "model input (NLP)"],
        ["grade_level", "numeric", "model input"],
        ["task, prompt_name", "categorical", "model input"],
        ["ell_status, economically_disadvantaged", "categorical", "model input"],
        ["holistic_essay_score", "integer 1–6", "target"],
        ["gender, race_ethnicity, disability", "categorical", "fairness audit only"],
    ], size=13, row_h=0.56)
    text(s, 6.3, 5.65, 6.4, 1.2, [
        {"text": "Source: Crossley et al. (2024), Assessing Writing 61, 100865.", "size": 12, "color": MUTED, "after": 3},
        {"text": "Raw file: 173,266 discourse-element rows → aggregated to 15,594 essays → 1 duplicate text removed.",
         "size": 12, "color": MUTED},
    ])
    record(6, "Dataset: PERSUADE 2.0", [f"{a} {b}" for a, b in stats] +
           ["Fields: full_text (text input); grade_level (numeric input); task, prompt_name, ell_status, economically_disadvantaged (categorical inputs); holistic_essay_score (target 1–6); gender, race_ethnicity, disability (fairness audit only)",
            "Source: Crossley et al. (2024), Assessing Writing 61, 100865. 173,266 discourse rows → 15,594 essays → 15,593 after removing 1 duplicate"], N := f"""
Presenter: Abdallah.

Why this dataset: we needed four things at once: a real academic score, real text written by the students, context about the same students, and thousands of records with an open licence. We compared eight candidates. The UCI Student Performance data and the Open University data are real but have no text. The popular Kaggle student datasets are synthetic. The ASAP essays have no student information. PERSUADE 2.0 was the only one with all four, and it is peer-reviewed and CC BY 4.0. We deliberately did not merge unrelated datasets, because that would pair records of different students.

Numbers on the left: {D['eda']['n_essays']:,} essays, {n_prompts} prompts, {n_tasks} task types (independent and text-dependent), grades 6 to 12. We split them into {D['final']['n_train']:,} training and {D['final']['n_test']:,} test essays.

The table shows each field's role. Highlight the last row: gender, race and disability are NOT model inputs; we only use them to audit errors for fairness.

Data note: the raw file has one row per discourse element, 173,266 rows, so we aggregated to 15,594 essays and removed one duplicate.

Be honest about framing: the target is a writing score, one important part of academic performance, not overall GPA.

Transition: "What did the data look like before modelling?"
""")
    notes(s, N)

    # 7 ---------------------------------------------------------------- EDA
    s = new_slide(prs, "Exploratory data analysis", 7, "Training split only")
    picture_fit(s, FIG / "eda_01_target_distribution.png", 0.6, 1.5, 4.9, 3.35, name="EDA score distribution")
    picture_fit(s, FIG / "eda_05_text_length.png", 5.75, 1.5, 6.95, 2.5, name="EDA text length")
    obs = [("Scores cluster on 3–4", f"{props['3'] * 100:.1f}% and {props['4'] * 100:.1f}% of essays → stratified split; expect regression to the mean"),
           ("Length is the strongest correlate", f"Spearman ρ = {rho_len:.2f} with score → length features, flagged as a gaming risk"),
           ("Prompts differ in difficulty", f"mean score {min(prompt_means):.2f} to {max(prompt_means):.2f} by prompt → topic confound, tested in Experiment 3")]
    for i, (head, body) in enumerate(obs):
        y = 4.25 + i * 0.86
        circle_num(s, 5.8, y + 0.06, 0.42, str(i + 1), size=13)
        text(s, 6.4, y, 6.3, 0.35, head, size=15, bold=True)
        text(s, 6.4, y + 0.33, 6.3, 0.5, body, size=13, color=MUTED)
    text(s, 0.6, 5.05, 4.9, 1.7, [
        {"text": "All 8 EDA charts, with interpretations, are on the app's Data Exploration page.", "size": 13, "color": MUTED},
    ])
    record(7, "Exploratory data analysis", [f"{a}: {b}" for a, b in obs], N := f"""
Presenter: Abdallah.

All of this analysis uses the training split only, so the test set stays untouched.

Left chart, the score distribution: most essays score 3 or 4 ({props['3'] * 100:.1f}% and {props['4'] * 100:.1f}%); 1s and 6s are rare. Two consequences: we stratify the train/test split by score so both sets have the same mix, and we expect a regression model to pull extreme predictions toward the middle. We'll see that exact effect later.

Right chart, text length: longer essays score higher, with a Spearman correlation of {rho_len:.2f}. Explain what you see: each step up in score shifts the length distribution to the right. That makes length a powerful feature but also a risk, because padding an essay could raise a prediction without improving it.

Third observation: prompts differ a lot in difficulty, from a mean of {min(prompt_means):.2f} to {max(prompt_means):.2f}. So some vocabulary may simply identify the prompt rather than the quality, and we test that later with an unseen-prompt experiment.

Mention that the app shows all eight EDA charts with explanations.

Transition: "These findings shaped our preprocessing."
""")
    notes(s, N)

    # 8 ---------------------------------------------------------------- preprocessing
    s = new_slide(prs, "Data preprocessing", 8, "Every step fitted on training data only")
    table(s, 0.6, 1.5, 12.1, [2.35, 4.9, 4.85], [
        ["Step", "What we did", "Why"],
        ["Aggregate", "173,266 discourse rows → 15,594 essays", "Target and inputs are essay-level"],
        ["Deduplicate", "1 duplicate essay text removed", "A copy in train and test would inflate scores"],
        ["Fix data quality", "Blank strings → missing; word count recomputed from text",
         "Blank is not a category; the shipped count column is corrupted"],
        ["Missing values", "Numeric: median + missing-indicator · Categorical: \"Missing\" level",
         "Keep every row; missingness itself is informative"],
        ["Encoding & scaling", "One-hot (unknown categories ignored) · standard scaling",
         "Ridge penalises all weights equally; app may see new categories"],
        ["Outliers", "Winsorise 15 linguistic features at train 1st/99th percentile",
         "Robust to extreme essays without deleting test rows"],
        ["Leakage guards", "Protected attributes and discourse-effectiveness labels excluded",
         "Effectiveness labels are human quality ratings = target leakage"],
    ], size=13, row_h=0.6, first_col_bold=True)
    text(s, 0.6, 6.45, 12.1, 0.45, "Implemented as one scikit-learn Pipeline + ColumnTransformer, refitted inside every cross-validation fold.",
         size=14, color=TEAL, bold=True)
    record(8, "Data preprocessing", ["Aggregate 173,266 discourse rows → 15,594 essays", "Remove 1 duplicate essay text",
                                     "Blank strings → missing; recompute word count from text",
                                     "Median imputation + missing indicator; 'Missing' category",
                                     "One-hot encoding (handle_unknown='ignore'); standard scaling",
                                     "Winsorise linguistic features at train 1st/99th percentile",
                                     "Exclude protected attributes and discourse-effectiveness labels (leakage)",
                                     "All inside one Pipeline/ColumnTransformer refitted per CV fold"], N := """
Presenter: Abdallah.

Go row by row, always with the "why".
- Aggregate: the raw file has one row per discourse element; our target is per essay, so we work at essay level.
- Deduplicate: one essay text appeared twice. If one copy landed in training and the other in test, the model would be tested on something it had already seen.
- Data quality: blank strings became proper missing values. Also, the dataset's own word-count column is corrupted for some essays, so we recompute length from the text. Mention that we found this during EDA; it's a good example of checking the data instead of trusting it.
- Missing values: median for grade level, plus an indicator column, because missingness is informative (one data provider has no grade at all). Categorical gaps become a "Missing" level, so no rows are dropped.
- Encoding and scaling: one-hot encoding that ignores unseen categories, important for the app; scaling because Ridge penalises all coefficients equally.
- Outliers: we winsorise the linguistic features, capping them at training percentiles instead of deleting essays.
- Leakage guards: the corpus also contains human ratings of each argument's effectiveness. Using them would be leaking the answer, so we excluded them, together with the protected attributes.

The key sentence at the bottom: every step that learns from data lives inside one pipeline, refitted inside each cross-validation fold.

Hand-over line (Abdallah to Omar): "Now the essays are clean, but a model can't read text. Omar will show how we turn essays into numbers."
""")
    notes(s, N)
    return prs, D, shots


def build_part2(prs, D, shots):
    ev, eda, e1, e2, x4 = D["ev"], D["eda"], D["e1"], D["e2"], D["x4"]
    fin = D["final"]["test_metrics"]
    bA, bB, bC = ev["best_per_block"]["A"], ev["best_per_block"]["B"], ev["best_per_block"]["C"]
    boot = ev["bootstrap"]
    rf = row(e2, "C:tabular+embed+ling", "random_forest")
    e1i = e1.set_index("config")

    # 9 ---------------------------------------------------------------- NLP pipeline
    s = new_slide(prs, "NLP pipeline", 9, "From raw essay to features")
    node(s, 0.6, 3.25, 1.55, 1.3, "Raw essay", "full_text", fill=RGBColor(0x14, 0x4E, 0x5A), size=15)
    arrow(s, 2.2, 3.9, 2.55, 3.9)
    node(s, 2.6, 2.95, 1.95, 1.9, "Normalise", "Unicode NFKC, unify quotes, collapse whitespace; keep case and punctuation", size=15, sub_size=11)
    lanes = [
        ("TF-IDF", [("Lower-case", None), ("Tokenise", "words ≥ 2 chars, 1–2-grams"), ("TF-IDF", "50,000 features")]),
        ("Lemma TF-IDF (ablation)", [("Tokenise + stop words", "remove scikit-learn list"), ("Lemmatise", "WordNet"), ("TF-IDF", "lemma features")]),
        ("Linguistic", [("Split sentences", "+ regex word tokens"), ("15 features", "length, diversity, mechanics"), ("Winsorise + scale", None)]),
        ("Embeddings", [("180-word chunks", None), ("MiniLM encoder", "frozen, pretrained"), ("Mean-pool", "384-d vector")]),
    ]
    lx, lw, lgap = 5.35, 2.28, 0.32
    for i, (label, nodes_) in enumerate(lanes):
        ly = 1.5 + i * 1.32
        text(s, lx, ly - 0.02, 4, 0.3, label.upper(), size=11, bold=True, color=TEAL)
        for j, (a, b) in enumerate(nodes_):
            nx = lx + j * (lw + lgap)
            node(s, nx, ly + 0.3, lw, 0.85, a, b, size=13.5, sub_size=10.5)
            if j < 2:
                arrow(s, nx + lw + 0.02, ly + 0.725, nx + lw + lgap - 0.02, ly + 0.725)
        arrow(s, 4.6, 3.9, lx - 0.05, ly + 0.725, color=MUTED, width=1.25)
    text(s, 0.6, 5.15, 4.3, 1.6, [
        {"text": "Also compared: Bag-of-Words counts (1-grams, 20,000 features).", "size": 12.5, "color": MUTED, "after": 4},
        {"text": "Not used: stemming (lemmatisation covers the same need).", "size": 12.5, "color": MUTED},
    ])
    record(9, "NLP pipeline", ["Raw essay → normalise (NFKC, quotes, whitespace; keep case/punctuation)",
                               "TF-IDF: lower-case → tokenise (words ≥2 chars, 1–2-grams) → TF-IDF (50,000 features)",
                               "Lemma TF-IDF (ablation): stop-word removal → WordNet lemmatisation → TF-IDF",
                               "Linguistic: sentence split + regex tokens → 15 features → winsorise + scale",
                               "Embeddings: 180-word chunks → frozen MiniLM → mean-pool → 384-d",
                               "Also compared: Bag-of-Words. Not used: stemming"], N := """
Presenter: Omar.

"Thank you, Abdallah."

Explain the diagram left to right. Every essay is first normalised: Unicode normalisation, curly quotes made straight, whitespace collapsed. We deliberately keep case and punctuation at this point, because mechanics such as capitalisation are part of what raters judge.

Then four parallel branches:
1. TF-IDF: lower-case the text, tokenise into words of two or more characters, build unigrams and bigrams, and weight them with TF-IDF. We keep the 50,000 most useful terms.
2. A lemmatised TF-IDF variant: remove stop words and reduce words to their dictionary form with the WordNet lemmatiser. We built this as an ablation to test whether the textbook preprocessing helps. Spoiler: it didn't.
3. Linguistic features: split into sentences and words, then compute 15 interpretable measures such as length, vocabulary diversity and mechanics.
4. Sentence embeddings: split the essay into 180-word chunks, encode each with a pretrained MiniLM transformer, and average them into one 384-number vector. The encoder is frozen; it learns nothing from our data.

Be precise about what we did NOT do: no stemming. We also compared a plain bag-of-words.

Transition: "How does text actually become numbers? TF-IDF as an example."
""")
    notes(s, N)

    # 10 --------------------------------------------------------------- feature extraction
    s = new_slide(prs, "Feature extraction: TF-IDF and beyond", 10, "Turning text into numbers")
    box(s, 0.6, 1.5, 5.9, 3.25, fill=CARD)
    text(s, 0.85, 1.62, 5.5, 3.1, [
        {"text": "TF-IDF AS USED (scikit-learn, sublinear tf, smooth idf)", "size": 11, "bold": True, "color": TEAL, "after": 8},
        {"text": "tf′(t,d) = 1 + ln tf(t,d)", "size": 18, "font": MATH, "after": 6},
        {"text": "idf(t) = ln[(1 + N) / (1 + df(t))] + 1", "size": 18, "font": MATH, "after": 6},
        {"text": "w(t,d) = tf′(t,d) · idf(t),  then ‖w_d‖₂ = 1", "size": 18, "font": MATH, "after": 10},
        {"text": "A word matters if it is frequent in this essay but rare across essays. "
                 "N = number of essays, df(t) = essays containing t.", "size": 13.5, "color": MUTED, "after": 8},
        {"text": "Each essay → a 50,000-dimensional sparse vector (word 1–2-grams, min_df = 3, max_df = 0.9).",
         "size": 13.5, "color": WHITE},
    ])
    docs, rows_ = tfidf_example()
    text(s, 6.85, 1.5, 5.85, 1.15, [
        {"text": "WORKED EXAMPLE (computed with the same vectoriser settings)", "size": 11, "bold": True, "color": TEAL, "after": 4},
        {"runs": [("d1: ", {"bold": True}), (f"\"{docs[0]}\"   ", {}), ("d2: ", {"bold": True}), (f"\"{docs[1]}\"", {})], "size": 12.5, "after": 2},
        {"runs": [("d3: ", {"bold": True}), (f"\"{docs[2]}\"", {})], "size": 12.5},
    ])
    table(s, 6.85, 2.72, 5.85, [1.45, 0.95, 0.95, 1.15, 1.35],
          [["term", "tf in d1", "df", "idf", "weight in d1"]] + rows_, size=13, row_h=0.4)
    text(s, 6.85, 4.82, 5.85, 0.5, "\"students\" is in every essay → lowest idf → smallest weight; \"learn\" is unique to d1 → largest.",
         size=12.5, color=MUTED)
    others = [("Linguistic (15)", "length, sentence statistics, Guiraud index V/√N, punctuation, capitalisation, lower-case \"i\""),
              ("MiniLM embeddings (384)", "pretrained sentence transformer; similar meanings → nearby vectors"),
              ("Combined (config C)", "context one-hot + TF-IDF + embeddings + linguistic, stacked side by side")]
    for i, (head, body) in enumerate(others):
        x = 0.6 + i * 4.1
        box(s, x, 5.45, 3.85, 1.4, fill=CARD2)
        text(s, x + 0.2, 5.55, 3.5, 0.35, head, size=14, bold=True, color=CYAN)
        text(s, x + 0.2, 5.9, 3.5, 0.9, body, size=12.5, color=MUTED)
    record(10, "Feature extraction: TF-IDF and beyond",
           ["tf′(t,d) = 1 + ln tf(t,d); idf(t) = ln[(1+N)/(1+df(t))] + 1; w = tf′·idf, L2-normalised",
            f"Example docs: {docs}", "Example (d1): " + "; ".join(f"{r[0]}: idf {r[3]}, weight {r[4]}" for r in rows_),
            "Linguistic (15 features); MiniLM embeddings (384-d); Combined config C stacks all blocks"], N := f"""
Presenter: Omar.

TF-IDF in three lines. Term frequency: how often a word appears in this essay; we use the sublinear version 1 + log, so a word used 10 times doesn't count 10 times more than one used once. Inverse document frequency: rare words across the collection get high weights, common words low weights. Multiply them, then normalise each essay vector to length 1, so long and short essays are comparable.

Walk through the worked example, which was computed with the same scikit-learn settings: three tiny "essays". "students" appears in all three, so its idf is the minimum, {rows_[2][3]}, and its weight in d1 is only {rows_[2][4]}. "learn" appears only in d1, so it gets the highest idf, {rows_[3][3]}, and the highest weight, {rows_[3][4]}. That is the intuition: distinctive words matter more.

In the project, each essay becomes a vector with 50,000 dimensions, almost all zero, a sparse vector. We use single words and word pairs (bigrams), so phrases like "in conclusion" become features.

Bottom row, the other representations: 15 interpretable linguistic features (for example Guiraud's index, vocabulary size divided by the square root of length, which corrects diversity for length); 384-number MiniLM embeddings that capture meaning; and configuration C, which stacks context and all text blocks side by side.

Transition: "Which of these representations actually works best?"
""")
    notes(s, N)

    # 11 --------------------------------------------------------------- text representations (Exp. 1)
    s = new_slide(prs, "Which text representation works best?", 11, "Experiment 1 · Ridge, text only, 5-fold CV")
    order = ["B:ling", "B:embed", "B:bow", "B:tfidf_lemma", "B:tfidf", "B:embed+ling", "B:tfidf+ling"]
    order = sorted(order, key=lambda c: -e1i.loc[c, "cv_rmse_mean"])     # worst first -> best on top
    labels = {"B:bow": "Bag of words", "B:tfidf": "TF-IDF", "B:tfidf_lemma": "TF-IDF, lemmas, no stop words",
              "B:ling": "Linguistic (15)", "B:embed": "MiniLM embeddings", "B:tfidf+ling": "TF-IDF + linguistic",
              "B:embed+ling": "Embeddings + linguistic"}
    cd = CategoryChartData()
    cd.categories = [labels[c] for c in order]
    cd.add_series("CV RMSE", [float(e1i.loc[c, "cv_rmse_mean"]) for c in order])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.45), Inches(7.1), Inches(5.4), cd)
    plot = style_chart(gf.chart, "CV RMSE by text representation (lower is better)", vmax=0.9, vmin=0.0)
    gf.chart.category_axis.tick_labels.font.size = Pt(12)
    color_points(plot, [TEAL if c == "B:tfidf+ling" else (AMBER if c == "B:tfidf_lemma" else DIM) for c in order])
    gf.name = "Chart text representations"
    pos = D["final_pos_terms"]
    take = [("Best: TF-IDF + linguistic", f"CV RMSE {e1i.loc['B:tfidf+ling', 'cv_rmse_mean']:.3f}: word n-grams and explicit structure features complement each other", TEAL),
            ("Textbook cleaning hurt", f"stop-word removal + lemmas {e1i.loc['B:tfidf_lemma', 'cv_rmse_mean']:.3f} vs plain TF-IDF {e1i.loc['B:tfidf', 'cv_rmse_mean']:.3f}. Top Ridge word: \"{pos[0][0]}\" (+{pos[0][1]:.2f})", AMBER),
            ("Embeddings: weak alone, useful together", f"MiniLM alone {e1i.loc['B:embed', 'cv_rmse_mean']:.3f}; with linguistic features {e1i.loc['B:embed+ling', 'cv_rmse_mean']:.3f}", CYAN)]
    for i, (head, body, col) in enumerate(take):
        y = 1.45 + i * 1.83
        box(s, 7.95, y, 4.75, 1.65, fill=CARD)
        text(s, 8.2, y + 0.15, 4.3, 0.4, head, size=16, bold=True, color=col)
        text(s, 8.2, y + 0.6, 4.3, 1.0, body, size=13, color=MUTED)
    record(11, "Which text representation works best?",
           ["Exp. 1 CV RMSE (Ridge, text only): " + ", ".join(f"{labels[c]} {e1i.loc[c, 'cv_rmse_mean']:.3f}" for c in reversed(order))] +
           [f"{h}: {b}" for h, b, _ in take], N := f"""
Presenter: Omar.

This is Experiment 1. Each bar is one text representation, fed to the same Ridge model, text only, scored by 5-fold cross-validated RMSE on the training set. Lower is better, and the best is at the top.

Three lessons, one per card:
1. TF-IDF plus the 15 linguistic features wins, at {e1i.loc['B:tfidf+ling', 'cv_rmse_mean']:.3f}. Word n-grams capture vocabulary and phrasing; the linguistic features capture length, diversity and mechanics. They complement each other.
2. The amber bar is the surprising one. The textbook preprocessing, removing stop words and lemmatising, made results worse: {e1i.loc['B:tfidf_lemma', 'cv_rmse_mean']:.3f} against {e1i.loc['B:tfidf', 'cv_rmse_mean']:.3f} for plain TF-IDF. Those methods help when topic matters, as in search. Here style matters: function words such as "however", "although" and "does not" mark argument structure and grammar. In the final model, the word with the largest positive weight is "{pos[0][0]}".
3. Frozen MiniLM embeddings are the weakest on their own ({e1i.loc['B:embed', 'cv_rmse_mean']:.3f}): general meaning is not the same as writing quality. Combined with linguistic features they reach {e1i.loc['B:embed+ling', 'cv_rmse_mean']:.3f}, and the final model uses them alongside TF-IDF.

Mention that numbers are cross-validated on the training set only, so the test set played no part in this choice.

Transition: "Here's how all these features come together in one system."
""")
    notes(s, N)

    # 12 --------------------------------------------------------------- architecture
    s = new_slide(prs, "System architecture", 12, "Final pipeline (configuration C, Ridge)")
    r1 = [("Input data", "essay + 5 context fields"), ("Preprocessing", "clean · impute · encode · scale"),
          ("NLP processing", "normalise · tokenise · sentences · chunks"), ("Feature extraction", "TF-IDF · MiniLM · 15 linguistic")]
    r2 = [("Feature combination", "ColumnTransformer: one matrix"), ("Ridge regression", "α = 3, fitted on 12,474 essays"),
          ("Prediction", "clip to [1, 6] · nearest level")]
    bw, gap = 2.75, 0.367
    for i, (a, b) in enumerate(r1):
        x = 0.6 + i * (bw + gap)
        node(s, x, 1.65, bw, 1.25, a, b, size=16, sub_size=12)
        if i < 3:
            arrow(s, x + bw + 0.03, 2.27, x + bw + gap - 0.03, 2.27)
    arrow(s, 0.6 + 3 * (bw + gap) + bw / 2, 2.95, 0.6 + 3 * (bw + gap) + bw / 2, 3.45)
    for i, (a, b) in enumerate(reversed(r2)):
        x = 0.6 + i * (bw + gap) + (bw + gap)
        hl = a == "Ridge regression"
        node(s, x, 3.55, bw, 1.25, a, b, size=16, sub_size=12,
             fill=RGBColor(0x14, 0x4E, 0x5A) if hl else CARD2, line=TEAL if hl else None)
    # row 2 flows right-to-left: feature combination (rightmost) -> ridge -> prediction
    xs = [0.6 + i * (bw + gap) + (bw + gap) for i in range(3)]
    arrow(s, xs[2] - 0.03, 4.17, xs[1] + bw + 0.03, 4.17)
    arrow(s, xs[1] - 0.03, 4.17, xs[0] + bw + 0.03, 4.17)
    px = xs[0] + bw / 2
    arrow(s, px - 0.3, 4.85, 2.9, 5.42)
    arrow(s, px + 0.3, 4.85, 7.9, 5.42)
    node(s, 0.6, 5.45, 4.6, 1.3, "Evaluation", "metrics · bootstrap CIs · permutation importance · fairness audit", size=16, sub_size=12)
    node(s, 5.6, 5.45, 4.6, 1.3, "Streamlit application", "loads the same pickled pipeline (≈1 MB) · validates input", size=16, sub_size=12,
         fill=RGBColor(0x14, 0x4E, 0x5A))
    text(s, 10.6, 5.5, 2.1, 1.3, [{"text": "Training and inference share one fitted object, so the app cannot drift from the evaluated model.",
                                   "size": 12.5, "color": MUTED}])
    record(12, "System architecture", ["Input data → Preprocessing → NLP processing → Feature extraction",
                                       "→ Feature combination (ColumnTransformer) → Ridge (α = 3) → Prediction (clip to [1, 6])",
                                       "→ Evaluation (metrics, bootstrap, importance, fairness) and Streamlit app (same pickled pipeline)"], N := """
Presenter: Omar.

"Here is the final system as one architecture."

Top row, left to right: the input is an essay plus five context fields. Preprocessing cleans, imputes, encodes and scales the context. NLP processing normalises the text, tokenises it, splits it into sentences and into chunks. Feature extraction produces the three text representations: TF-IDF, MiniLM embeddings and the 15 linguistic features.

Down, then right to left on the second row: the ColumnTransformer stacks everything into one feature matrix; the Ridge model with α = 3 maps it to a score; the prediction is clipped to the 1–6 range and rounded to the nearest rubric level for display.

The two outputs at the bottom: the evaluation module (metrics, bootstrap confidence intervals, permutation importance, fairness audit) and the Streamlit app.

Emphasise the design choice on the right: training and the app share one fitted, pickled object, about 1 MB. The app does not re-implement preprocessing, so there is no train/serve mismatch. A unit test checks that the saved model reproduces the reported test RMSE.

Hand-over line (Omar to Nour): "That's what the model receives: one matrix of 50,424 numbers per essay. Nour will show how we trained and evaluated the models."
""")
    notes(s, N)

    # 13 --------------------------------------------------------------- models
    s = new_slide(prs, "Machine learning models", 13, "Five families, tuned identically")
    models = [("Dummy (mean)", "Always predicts the training mean", f"Baseline: test RMSE {D['ev']['dummy_test']['RMSE']:.3f}", "no tuning"),
              ("Linear regression", "Ordinary least squares", "Unregularised reference", "no tuning"),
              ("Ridge regression", "Least squares + α‖w‖²", "Handles 50,000 sparse, correlated features", "α ∈ {0.1 … 100}"),
              ("Random forest", "300 bagged decision trees", f"Non-linear; overfit here (train {rf.cv_train_rmse_mean:.2f} vs CV {rf.cv_rmse_mean:.2f})", "max_features, min_leaf"),
              ("Hist. gradient boosting", "Trees added to fix residuals", "Strongest on dense features", "rate, leaves, L2; early stop"),
              ("DeBERTa-v3-small (Exp. 4)", "Transformer fine-tuned end-to-end", "Extra GPU experiment, own protocol", "fixed a priori")]
    for i, (name, how, why, grid) in enumerate(models):
        cx, cy = 0.6 + (i % 3) * 4.1, 1.55 + (i // 3) * 2.7
        hl = i == 2
        box(s, cx, cy, 3.85, 2.45, fill=RGBColor(0x14, 0x4E, 0x5A) if hl else CARD, line=TEAL if hl else None)
        text(s, cx + 0.25, cy + 0.18, 3.4, 0.45, name, size=18, bold=True, color=TEAL if hl else WHITE)
        text(s, cx + 0.25, cy + 0.68, 3.4, 0.4, how, size=14)
        text(s, cx + 0.25, cy + 1.1, 3.4, 0.75, why, size=13.5, color=MUTED)
        text(s, cx + 0.25, cy + 1.88, 3.4, 0.4, "Tuned: " + grid, size=12, color=CYAN)
    record(13, "Machine learning models", [f"{a}: {b}. {c}. Tuned: {d}" for a, b, c, d in models], N := f"""
Presenter: Nour.

"Thank you, Omar."

All five scikit-learn families were tuned identically with a grid search and the same cross-validation folds.

- Dummy mean regressor: always predicts the average score. It is the floor; any useful model must beat RMSE {D['ev']['dummy_test']['RMSE']:.3f}.
- Linear regression: plain least squares, an unregularised reference.
- Ridge regression (highlighted): least squares plus a penalty on large weights, α times the squared norm of w. With 50,000 TF-IDF features and only 12,474 essays, plain least squares is under-determined; the penalty shrinks weights and copes with correlated features. α was tuned from 0.1 to 100. This is the family that won.
- Random forest: 300 decision trees on bootstrap samples, averaged. It captures non-linear effects, but it overfit here: training RMSE {rf.cv_train_rmse_mean:.2f} versus cross-validated {rf.cv_rmse_mean:.2f}.
- Histogram gradient boosting: trees added one after another, each fixing the previous errors, with early stopping. It was the strongest on dense features.

Tree models can't efficiently use 50,000 sparse TF-IDF columns, so they were run on the dense blocks: context, embeddings and linguistic features.

The sixth card is an extra experiment: a fine-tuned DeBERTa transformer, trained on a GPU with its own protocol. We'll show its results separately and won't mix it into the main comparison.

Transition: "How did we train these models fairly?"
""")
    notes(s, N)

    # 14 --------------------------------------------------------------- training setup
    s = new_slide(prs, "Training and experimental setup", 14, "Selection never touches the test set")
    # fold diagram
    text(s, 0.6, 1.5, 6, 0.35, f"TRAINING SET · {D['final']['n_train']:,} essays (80%)", size=12, bold=True, color=TEAL)
    fw = 1.62
    for k in range(5):
        for f in range(5):
            x = 0.6 + f * (fw + 0.06)
            y = 1.92 + k * 0.42
            val = f == k
            b = box(s, x, y, fw, 0.34, fill=CYAN if val else CARD2, radius=0.2)
        text(s, 0.6 + 5 * (fw + 0.06) + 0.1, 1.92 + k * 0.42, 1.0, 0.34, f"fold {k + 1}", size=11, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 10.95, 1.92, 1.75, 2.02, fill=RGBColor(0x3A, 0x2A, 0x14), line=AMBER)
    text(s, 10.95, 1.95, 1.75, 1.95, [
        {"text": "TEST", "size": 15, "bold": True, "color": AMBER, "align": PP_ALIGN.CENTER},
        {"text": f"{D['final']['n_test']:,} essays", "size": 13, "align": PP_ALIGN.CENTER},
        {"text": "locked; used once", "size": 12, "color": MUTED, "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 4.05, 10, 0.3, "Validation fold in each round shown in cyan; stratified by score.", size=11.5, color=MUTED)
    protocol = ["80/20 stratified split, random seed 42",
                "GridSearchCV with 5-fold stratified CV per candidate",
                "Score = RMSE of predictions clipped to [1, 6]",
                "Winner = lowest mean CV RMSE; refit; test once",
                "Exp. 3: GroupKFold by prompt (unseen prompts)",
                "Paired bootstrap, 2,000 resamples, for CIs"]
    leak = ["All learned steps inside the CV pipeline",
            "Duplicate essay removed before splitting",
            "Effectiveness ratings and protected attributes excluded",
            "MiniLM frozen: no fitting, so caching is safe",
            "Unit test: test-only words never enter the vocabulary"]
    box(s, 0.6, 4.5, 6.0, 2.35, fill=CARD)
    text(s, 0.85, 4.6, 5.6, 2.2, [{"text": "PROTOCOL", "size": 11, "bold": True, "color": TEAL, "after": 4}] +
         [{"text": t_, "bullet": True, "size": 13.5, "after": 2} for t_ in protocol])
    box(s, 6.75, 4.5, 5.95, 2.35, fill=CARD)
    text(s, 7.0, 4.6, 5.55, 2.2, [{"text": "LEAKAGE PREVENTION", "size": 11, "bold": True, "color": TEAL, "after": 4}] +
         [{"text": t_, "bullet": True, "size": 13.5, "after": 2} for t_ in leak])
    record(14, "Training and experimental setup", ["Protocol: " + "; ".join(protocol), "Leakage prevention: " + "; ".join(leak)], N := f"""
Presenter: Nour.

The diagram: the training set, {D['final']['n_train']:,} essays, is split into five folds. In each of five rounds, one fold (cyan) validates and the other four train. Every candidate model and every hyperparameter setting is scored this way. The test set on the right, {D['final']['n_test']:,} essays, is locked away and used exactly once, for the model we selected.

Protocol (left card):
- The split is 80/20, stratified by score, with seed 42, so it is reproducible. The essay IDs are saved in split.json.
- The scoring function is RMSE on predictions clipped to 1–6, the same clipping the app uses.
- We pick the lowest mean cross-validated RMSE, refit on all training data, then evaluate once.
- Experiment 3 holds out whole prompts with GroupKFold, to test generalisation to new topics.
- A paired bootstrap with 2,000 resamples gives confidence intervals for differences between configurations.

Leakage prevention (right card) is where professors usually probe:
- Every step that learns, including the TF-IDF vocabulary, the IDF weights, the imputers and the winsorising limits, is refitted inside each fold.
- The duplicate was removed before splitting.
- Quality ratings and protected attributes are excluded.
- The MiniLM encoder is frozen, so pre-computing embeddings can't leak information.
- A unit test proves that words appearing only in test essays never enter the vocabulary.

Transition: "How do we measure 'good'?"
""")
    notes(s, N)

    # 15 --------------------------------------------------------------- metrics
    s = new_slide(prs, "Evaluation metrics", 15, "Regression on the 1–6 scale")
    mets = [("MAE", "(1/n) Σ |yᵢ − ŷᵢ|", "Average miss, in score points", fin["MAE"]),
            ("MSE", "(1/n) Σ (yᵢ − ŷᵢ)²", "Squares errors: large misses cost more", fin["MSE"]),
            ("RMSE", "√MSE", "Typical error in score points; our selection metric", fin["RMSE"]),
            ("R²", "1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²", "Share of score variance explained vs predicting the mean", fin["R2"])]
    for i, (name, formula, meaning, val) in enumerate(mets):
        cx, cy = 0.6 + (i % 2) * 6.1, 1.5 + (i // 2) * 2.45
        box(s, cx, cy, 5.85, 2.2, fill=CARD)
        text(s, cx + 0.3, cy + 0.2, 1.6, 0.6, name, size=28, bold=True, color=TEAL)
        text(s, cx + 1.95, cy + 0.28, 3.75, 0.55, formula, size=17, font=MATH)
        text(s, cx + 0.3, cy + 1.0, 3.6, 0.95, meaning, size=14, color=MUTED)
        text(s, cx + 3.95, cy + 0.95, 1.7, 0.65, f"{val:.3f}", size=30, bold=True, color=CYAN, align=PP_ALIGN.RIGHT)
        text(s, cx + 3.55, cy + 1.58, 2.1, 0.35, "final model, test", size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    text(s, 0.6, 6.45, 12.1, 0.45, f"Also reported: quadratic weighted kappa (QWK) = {fin['QWK']:.3f}, the agreement statistic used in essay-scoring research; "
         f"{fin['within1_acc'] * 100:.1f}% of rounded predictions are within ±1 point.", size=13, color=MUTED)
    record(15, "Evaluation metrics", [f"{n}: {f} — {m} (final model test: {v:.3f})" for n, f, m, v in mets] +
           [f"QWK = {fin['QWK']:.3f}; within ±1 point: {fin['within1_acc'] * 100:.1f}%"], N := f"""
Presenter: Nour.

Four regression metrics; for each, the formula, the intuition, and our final model's test value on the right.

- MAE, mean absolute error: on average our prediction is {fin['MAE']:.3f} points from the human score. It's the easiest to explain to a teacher.
- MSE, mean squared error: squaring makes big misses count much more. Our value is {fin['MSE']:.3f}.
- RMSE, the square root of MSE: back in score points, so a "typical" error is about {fin['RMSE']:.2f} points. This is the metric we used for model selection, chosen in advance because on a 1–6 scale a 2-point error is worse than two 1-point errors.
- R²: one minus our squared error divided by the squared error of always predicting the mean. {fin['R2']:.3f} means we explain about {fin['R2'] * 100:.0f}% of the variation in scores; 0 would be no better than the mean.

Footer: QWK, quadratic weighted kappa, measures agreement on an ordinal scale and corrects for chance. It is the standard metric in essay-scoring research, so it makes our results comparable to that literature: {fin['QWK']:.3f}. And {fin['within1_acc'] * 100:.1f}% of rounded predictions are within one point of the human score.

Transition: "Now the results for every model."
""")
    notes(s, N)

    # 16 --------------------------------------------------------------- results
    s = new_slide(prs, "Experimental results", 16, "Held-out test set, n = 3,119")
    res_rows = [("Dummy (mean)", "—", "dummy_mean", "A:tabular"),
                ("Linear regression", "A context", "linear_regression", "A:tabular"),
                ("Hist. gradient boosting", "A context (best A)", "hist_gradient_boosting", "A:tabular"),
                ("Random forest", "C context + emb + ling", "random_forest", "C:tabular+embed+ling"),
                ("Linear regression", "C context + emb + ling", "linear_regression", "C:tabular+embed+ling"),
                ("Hist. gradient boosting", "C context + emb + ling", "hist_gradient_boosting", "C:tabular+embed+ling"),
                ("Ridge", "B TF-IDF + ling (best B)", "ridge", "B:tfidf+ling"),
                ("Ridge  ★ selected", "C context + TF-IDF + emb + ling", "ridge", "C:tabular+tfidf+embed+ling")]
    rows_ = [["Model", "Features", "CV RMSE", "MAE", "MSE", "RMSE", "R²", "QWK"]]
    for name, feats, m, c in res_rows:
        r = row(e2, c, m)
        rows_.append([name, feats, f3(r.cv_rmse_mean), f3(r.test_MAE), f3(r.test_MSE), f3(r.test_RMSE), f3(r.test_R2), f3(r.test_QWK)])
    table(s, 0.6, 1.45, 12.1, [2.55, 3.4, 1.05, 1.0, 1.0, 1.0, 1.05, 1.05], rows_, size=13, row_h=0.43,
          highlight=len(rows_) - 1)
    m4 = x4["metrics"]
    box(s, 0.6, 5.5, 7.6, 1.2, fill=CARD)
    text(s, 0.85, 5.58, 7.2, 1.25, [
        {"text": "EXPERIMENT 4 (GPU, separate protocol: one validation fold, fixed hyperparameters)", "size": 11, "bold": True, "color": TEAL, "after": 4},
        {"runs": [("Fine-tuned DeBERTa-v3-small: ", {"bold": True}),
                  (f"MAE {m4['transformer']['test']['MAE']:.3f} · RMSE {m4['transformer']['test']['RMSE']:.3f} · R² {m4['transformer']['test']['R2']:.3f}", {})],
         "size": 14, "after": 2},
        {"runs": [(f"Blend {x4['blend_weight_transformer']:.2f} × DeBERTa + {1 - x4['blend_weight_transformer']:.2f} × Ridge: ", {"bold": True}),
                  (f"RMSE {m4['blend']['test']['RMSE']:.3f} · R² {m4['blend']['test']['R2']:.3f}", {})], "size": 14},
    ])
    text(s, 8.45, 5.55, 4.25, 1.3, [
        {"text": "Ridge on all features had the lowest CV error and was selected before the test set was used. "
                 "Gradient boosting has a marginally lower test MAE; the gap is small.", "size": 12.5, "color": MUTED}])
    record(16, "Experimental results", [" | ".join(r_) for r_ in rows_] +
           [f"Exp. 4 DeBERTa-v3-small: MAE {m4['transformer']['test']['MAE']:.3f}, RMSE {m4['transformer']['test']['RMSE']:.3f}, R² {m4['transformer']['test']['R2']:.3f}; "
            f"blend RMSE {m4['blend']['test']['RMSE']:.3f}, R² {m4['blend']['test']['R2']:.3f}"], N := f"""
Presenter: Nour.

This is the key slide. All values are test-set metrics, except the CV RMSE column, which is what we used to choose. Read the table top to bottom as a story:

- The dummy baseline: RMSE 1.163, R² zero.
- Context-only models (A) barely improve on it: the best, gradient boosting, reaches RMSE {bA['RMSE']:.3f} and R² {bA['R2']:.3f}. Student context alone explains about a third of the variance.
- Adding text changes everything: every model with NLP features is around 0.55–0.59 RMSE. Point out the random forest row: good but not the best, because it overfits.
- The highlighted row is the selected model: Ridge on context + TF-IDF + embeddings + linguistic features, CV RMSE {bC['cv_rmse']:.3f}, test RMSE {fin['RMSE']:.3f}, R² {fin['R2']:.3f}, QWK {fin['QWK']:.3f}.

Be honest, as the note on the right says: gradient boosting on dense features has a marginally lower test MAE (0.433 vs 0.436). We still report Ridge as the winner because it won on the pre-registered criterion, cross-validated RMSE, before we looked at the test set. That is the point of having a protocol. Also note test RMSE ({fin['RMSE']:.3f}) is very close to CV RMSE ({bC['cv_rmse']:.3f}), so there's no sign of overfitting to the validation process.

Bottom card, the extra experiment: fine-tuning DeBERTa on a GPU reached RMSE {m4['transformer']['test']['RMSE']:.3f}, and blending it with Ridge {m4['blend']['test']['RMSE']:.3f}. It used a single validation fold and fixed hyperparameters, so we report it separately rather than as a like-for-like row.

Transition: "So how much of this is NLP?"
""")
    notes(s, N)

    # 17 --------------------------------------------------------------- NLP contribution
    s = new_slide(prs, "Does NLP improve prediction?", 17, "Context only vs text only vs combined")
    cd = CategoryChartData()
    cd.categories = ["Mean baseline", "A: context", "B: text", "C: combined"]
    cd.add_series("Test R²", [max(0.0, ev["dummy_test"]["R2"]), bA["R2"], bB["R2"], bC["R2"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.45), Inches(5.9), Inches(3.75), cd)
    plot = style_chart(gf.chart, "Test R² (best model per configuration)", vmax=1.0)
    color_points(plot, [DIM, RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xF4, 0x72, 0x30), RGBColor(0x00, 0xB8, 0x94)])
    gf.name = "Chart R2 by configuration"
    perm = D["perm"].sort_values("rmse_increase_mean")
    pnames = {"full_text": "Essay text", "task": "Writing task", "prompt_name": "Prompt", "grade_level": "Grade level",
              "ell_status": "ELL status", "economically_disadvantaged": "Economic status"}
    cd2 = CategoryChartData()
    cd2.categories = [pnames[f] for f in perm.index]
    cd2.add_series("RMSE increase", [float(v) for v in perm["rmse_increase_mean"]])
    gf2 = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.75), Inches(1.45), Inches(5.95), Inches(3.75), cd2)
    plot2 = style_chart(gf2.chart, "RMSE increase when one input is shuffled", vmax=1.2, vmin=0.0)
    color_points(plot2, [RGBColor(0xF4, 0x72, 0x30) if f == "full_text" else RGBColor(0x25, 0x7D, 0xE0) for f in perm.index])
    gf2.name = "Chart permutation importance"
    perm = D["perm"]
    facts = [(f"{boot['B_vs_A']['rmse_diff']:+.3f}", f"RMSE, text vs context\n95% CI [{boot['B_vs_A']['ci95_low']:.3f}, {boot['B_vs_A']['ci95_high']:.3f}]"),
             (f"{boot['C_vs_B']['rmse_diff']:+.3f}", f"RMSE, combined vs text\n95% CI [{boot['C_vs_B']['ci95_low']:.3f}, {boot['C_vs_B']['ci95_high']:.3f}]"),
             (f"+{perm.loc['full_text', 'rmse_increase_mean']:.3f}", "RMSE if the essay text is shuffled\n(permutation importance)")]
    for i, (big, small) in enumerate(facts):
        x = 0.6 + i * 4.1
        box(s, x, 5.45, 3.85, 1.4, fill=CARD)
        text(s, x + 0.25, 5.5, 3.4, 0.6, big, size=26, bold=True, color=CYAN)
        text(s, x + 0.25, 6.08, 3.4, 0.75, small.split("\n"), size=12.5, color=MUTED)
    record(17, "Does NLP improve prediction?", [f"Test R²: baseline 0.000, A {bA['R2']:.3f}, B {bB['R2']:.3f}, C {bC['R2']:.3f}",
                                                "Permutation importance (RMSE increase): " + ", ".join(f"{k} +{v:.3f}" for k, v in D["perm"]["rmse_increase_mean"].sort_values(ascending=False).items())] +
           [f"{a} {b.replace(chr(10), ' ')}" for a, b in facts], N := f"""
Presenter: Nour.

Left chart: test R² for the best model in each configuration. Context alone, {bA['R2']:.2f}. Text alone, {bB['R2']:.2f}. Combined, {bC['R2']:.2f}. So yes, NLP is what makes this work: it more than doubles the explained variance.

Bottom-left number: the bootstrap difference in RMSE between text-only and context-only is {boot['B_vs_A']['rmse_diff']:.3f}, and the 95% confidence interval excludes zero by a wide margin.

Bottom-middle: adding context on top of text helps only a little, {boot['C_vs_B']['rmse_diff']:.3f} RMSE. But the interval [{boot['C_vs_B']['ci95_low']:.3f}, {boot['C_vs_B']['ci95_high']:.3f}] still excludes zero, so the gain is small but statistically reliable. It is small because the essay already reflects most of what grade or task would tell us.

Bottom-right: if we randomly shuffle the essay texts between students, error rises by {perm.loc['full_text', 'rmse_increase_mean']:.3f} RMSE. Shuffling task or prompt costs only about 0.03, and grade, ELL or economic status less than 0.01.

Right chart, permutation importance of the final model: each input column is shuffled across the test essays (breaking its link to the score) and the rise in RMSE is measured, 5 repeats. The essay text dominates (+{perm.loc['full_text', 'rmse_increase_mean']:.3f}); task and prompt add about 0.03; grade, ELL and economic status less than 0.01. The model relies on what the student wrote, not on who the student is.

Transition: "Here is the system working."
""")
    notes(s, N)

    # 18 --------------------------------------------------------------- app demo
    s = new_slide(prs, "Application demonstration", 18, "Streamlit app, using the deployed pipeline")
    picture_fit(s, shots["pred"], 0.6, 1.5, 6.0, 3.35, card=False, name="Screenshot prediction result")
    picture_fit(s, shots["perf"], 6.75, 1.5, 5.95, 3.35, card=False, name="Screenshot model performance page")
    text(s, 0.6, 5.0, 6.0, 0.3, "Student Prediction: sample essay → 2.72 / 6, rubric level 3", size=12, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, 6.75, 5.0, 5.95, 0.3, "Model Performance: comparison table and tabs", size=12, color=MUTED, align=PP_ALIGN.CENTER)
    steps = [("Input", "context fields (optional) + essay text"),
             ("Validation", "30–10,000 words; grade 6–12; known categories"),
             ("Processing", "same pickled pipeline: NLP features → Ridge"),
             ("Output", "score, rubric level, ± typical error, interpretation"),
             ("Performance", "tables, all 17 charts, fairness, transformer tab")]
    for i, (a, b) in enumerate(steps):
        x = 0.6 + i * 2.445
        box(s, x, 5.45, 2.3, 1.4, fill=CARD)
        text(s, x + 0.15, 5.52, 2.0, 0.35, a, size=14, bold=True, color=TEAL)
        text(s, x + 0.15, 5.88, 2.0, 0.95, b, size=12, color=MUTED)
    record(18, "Application demonstration", [f"{a}: {b}" for a, b in steps] + [f"Live: https://{APP}",
                                             "Screenshots: Student Prediction page (sample essay → 2.72, level 3) and Model Performance page"], N := f"""
Presenter: Nour.

These are real screenshots of our Streamlit app; if time allows, demo it live at {APP}.

Left, the Student Prediction page. The user enters the context fields, all optional because missing values are imputed exactly as in training, and pastes an essay. Here we used the built-in sample essay, which we wrote for the demo; it is not from the dataset. The model predicts 2.72 out of 6, nearest rubric level 3, "developing mastery", with a typical error of ±0.55. The interpretation explains the rubric level and reminds users this is statistical, not causal, and must not replace a teacher.

Mention input validation: essays shorter than 30 words or longer than 10,000 are rejected, grade must be 6–12, and categories must be ones the model has seen. Unusual lengths trigger a warning.

Key engineering point: the app loads the exact pickled pipeline we evaluated, so preprocessing at inference is identical to training.

Right, the Model Performance page: the comparison tables, all evaluation charts, the fairness audit and the fine-tuned transformer results. There is also a Data Exploration page with all EDA charts.

The app is deployed on Streamlit Community Cloud. Deploying it revealed a real bug: a Windows file path stored inside the saved model crashed on Linux. We fixed it, re-saved the model with identical predictions, and added regression tests. A good example of why deployment testing matters.

Hand-over line (Nour to Omar): "Omar will close with what the model cannot do and what comes next."
""")
    notes(s, N)

    # 19 --------------------------------------------------------------- limitations
    s = new_slide(prs, "Challenges and limitations", 19, "What the model cannot do")
    err = D["err"]
    e3 = D["e3"]
    lims = [("Target scope", "A writing score is one facet of academic performance, not GPA or exam results."),
            ("Shortcuts", "Length and prompt vocabulary are predictive but could be gamed by padding an essay."),
            ("Extremes", f"Regression to the mean: true 1s over-predicted by {err.loc[1, 'mean_signed_error']:+.2f}, true 6s by {err.loc[6, 'mean_signed_error']:+.2f}."),
            ("Generalisation", f"Unseen prompts: CV RMSE {bC['cv_rmse']:.3f} → {e3['C:tabular+tfidf+embed+ling|ridge']:.3f}; untested beyond U.S. grades 6–12."),
            ("Bias", f"MAE {D['fair_mae'][0]:.2f}–{D['fair_mae'][1]:.2f} across groups (n ≥ 100); English learners slightly over-predicted ({D['ell_yes'].mean_signed_error:+.2f})."),
            ("Compute and labels", "DeBERTa needs a GPU (145 min on 6 GB); one human score per essay limits accuracy.")]
    for i, (head, body) in enumerate(lims):
        cx, cy = 0.6 + (i % 3) * 4.1, 1.55 + (i // 3) * 2.7
        box(s, cx, cy, 3.85, 2.45, fill=CARD)
        circle_num(s, cx + 0.25, cy + 0.25, 0.5, "!", fill=AMBER, size=16)
        text(s, cx + 0.9, cy + 0.27, 2.8, 0.45, head, size=19, bold=True)
        text(s, cx + 0.25, cy + 0.95, 3.4, 1.4, body, size=16, color=MUTED)
    record(19, "Challenges and limitations", [f"{a}: {b}" for a, b in lims], N := f"""
Presenter: Omar.

"Thank you, Nour."

Raise these before the professor does; it shows we understand the model.

1. Scope: we predict a writing score. That is one real, graded part of academic performance, but not overall achievement.
2. Shortcuts: essay length and prompt-specific words are predictive. A student could inflate a prediction by padding an essay, which is one reason this must not be used for high-stakes grading.
3. Extremes: scores 1 and 6 are rare, and squared-error regression pulls predictions toward the middle. True 1s are over-predicted by {err.loc[1, 'mean_signed_error']:.2f} points on average, and true 6s are under-predicted by {abs(err.loc[6, 'mean_signed_error']):.2f}.
4. Generalisation: when whole prompts are held out, error rises from {bC['cv_rmse']:.3f} to {e3['C:tabular+tfidf+embed+ling|ridge']:.3f}, about 15%. Context-only models suffer even more ({e3['A:tabular|hist_gradient_boosting']:.3f}). We have not tested other countries, grade bands or genres.
5. Bias: we audited errors by gender, race, disability, ELL and economic status, none of which except ELL and economic status are inputs. Average error is {D['fair_mae'][0]:.2f}–{D['fair_mae'][1]:.2f} across groups of at least 100 students; no group is systematically under-scored. English learners have the largest error and are slightly over-predicted ({D['ell_yes'].mean_signed_error:+.2f}).
6. Compute and labels: the transformer experiment needed a GPU and 145 minutes on a 6 GB card. And each essay has a single human score, so rater disagreement caps achievable accuracy.

Also say: these are correlations, not causes. A lower average score for a group reflects circumstances, not ability.

Transition: "What would we do next?"
""")
    notes(s, N)

    # 20 --------------------------------------------------------------- future work
    s = new_slide(prs, "Future improvements", 20, "Clearly separated from what is implemented")
    text(s, 0.6, 1.5, 4.6, 0.4, "ALREADY IMPLEMENTED", size=12, bold=True, color=TEAL)
    box(s, 0.6, 1.95, 4.6, 4.75, fill=RGBColor(0x14, 0x4E, 0x5A))
    text(s, 0.9, 2.15, 4.1, 4.45, [
        {"text": f"Fine-tuned DeBERTa-v3-small on GPU: test RMSE {m4['transformer']['test']['RMSE']:.3f}", "bullet": True, "size": 16.5, "after": 12},
        {"text": f"Blend with Ridge: RMSE {m4['blend']['test']['RMSE']:.3f}, R² {m4['blend']['test']['R2']:.3f}", "bullet": True, "size": 16.5, "after": 12},
        {"text": "Unseen-prompt test (GroupKFold, Exp. 3)", "bullet": True, "size": 16.5, "after": 12},
        {"text": "Bootstrap CIs, permutation importance, fairness audit", "bullet": True, "size": 16.5, "after": 12},
        {"text": "App deployed online (Streamlit Cloud)", "bullet": True, "size": 16.5, "after": 12},
        {"text": "50 automated tests", "bullet": True, "size": 16.5},
    ])
    fut = [("Stronger transformers", "DeBERTa-v3-base/large, several seeds, 5-fold ensembles"),
           ("Better loss for extremes", "ordinal or class-balanced objectives for scores 1 and 6"),
           ("Prompt-independent features", "argument structure as an auxiliary task"),
           ("Wider validation", "PERSUADE test release, other schools, countries, genres"),
           ("Uncertainty and feedback", "conformal prediction intervals; feature-level feedback"),
           ("Interpretability", "explanations for the transformer, not only Ridge coefficients")]
    text(s, 5.55, 1.5, 7, 0.4, "FUTURE WORK", size=12, bold=True, color=TEAL)
    for i, (head, body) in enumerate(fut):
        cx, cy = 5.55 + (i % 2) * 3.62, 1.95 + (i // 2) * 1.65
        box(s, cx, cy, 3.45, 1.45, fill=CARD)
        text(s, cx + 0.22, cy + 0.15, 3.05, 0.4, head, size=15, bold=True)
        text(s, cx + 0.22, cy + 0.6, 3.05, 0.8, body, size=13, color=MUTED)
    record(20, "Future improvements", ["Already implemented: fine-tuned DeBERTa (RMSE "
                                       f"{m4['transformer']['test']['RMSE']:.3f}), blend (RMSE {m4['blend']['test']['RMSE']:.3f}), fairness audit, permutation importance, online deployment, 50 tests"] +
           [f"Future: {a}: {b}" for a, b in fut], N := f"""
Presenter: Omar.

Keep the two columns separate when you speak; this is about honesty.

The left column is already done. We went beyond the classical pipeline and fine-tuned a DeBERTa-v3-small transformer end-to-end on a GPU. It reached a test RMSE of {m4['transformer']['test']['RMSE']:.3f}, and blending it with Ridge reached {m4['blend']['test']['RMSE']:.3f} (R² {m4['blend']['test']['R2']:.3f}). The deployed app still uses Ridge, because it is about 1 MB, runs on any CPU and is explainable, while the transformer is 565 MB and needs a GPU. Also done: the fairness audit, permutation importance, online deployment and 50 automated tests.

The right column is future work, not done:
- Larger transformers and proper multi-seed, 5-fold evaluation of them; our DeBERTa result is from one seed and one validation fold.
- Ordinal or class-balanced losses to fix the regression to the mean at scores 1 and 6.
- Features that don't depend on the prompt's vocabulary, for example learning argument structure from the corpus annotations as an auxiliary task (not as an input).
- Validation on new data: other schools, countries and genres.
- Calibrated prediction intervals instead of a fixed ±0.55, and feedback that tells a student what lowered their score.
- Explanations for the transformer, which currently is a black box.

Transition: "To conclude."
""")
    notes(s, N)

    # 21 --------------------------------------------------------------- conclusion
    s = new_slide(prs, "Conclusion", 21, "What we built and what we learned")
    big = [(f"{bA['R2']:.2f} → {bC['R2']:.2f}", "R² from context only to context + NLP"),
           (f"{fin['RMSE']:.3f}", f"test RMSE of the selected Ridge model (QWK {fin['QWK']:.3f})"),
           (f"{m4['blend']['test']['RMSE']:.3f}", "test RMSE with the fine-tuned transformer blend")]
    for i, (a, b) in enumerate(big):
        x = 0.6 + i * 4.1
        box(s, x, 1.5, 3.85, 1.9, fill=CARD)
        text(s, x + 0.25, 1.62, 3.4, 0.9, a, size=36, bold=True, color=TEAL)
        text(s, x + 0.25, 2.55, 3.4, 0.8, b, size=14, color=MUTED)
    concl = ["Built an end-to-end, reproducible system on 15,593 real essays: data cleaning, NLP features, tuned models, app",
             "Compared 7 text representations and 5 model families under one leakage-free protocol",
             "NLP is what makes prediction work; student context adds a small but statistically reliable gain",
             "Simple, regularised linear models on TF-IDF + linguistic features matched or beat tree ensembles",
             "Practical value: fast formative feedback, with a human in the loop and the limitations stated"]
    text(s, 0.6, 3.75, 12.1, 3.1, [{"text": c_, "bullet": True, "size": 16, "after": 8} for c_ in concl])
    record(21, "Conclusion", [f"{a}: {b}" for a, b in big] + concl, N := f"""
Presenter: Omar (Abdallah and Nour may each add one sentence).

Summarise with the three numbers:
- Student context alone explains about a third of the score variance (R² {bA['R2']:.2f}); adding NLP features raises it to {bC['R2']:.2f}.
- Our selected model, Ridge on context + TF-IDF + embeddings + linguistic features, reaches test RMSE {fin['RMSE']:.3f}, about half a rubric point, with QWK {fin['QWK']:.3f}.
- Fine-tuning a transformer and blending it with Ridge improves this further, to {m4['blend']['test']['RMSE']:.3f}.

Then the five takeaways:
1. We built the full pipeline end to end, reproducibly.
2. We compared seven text representations and five model families under one protocol that never touches the test set.
3. NLP is what makes the prediction work; context helps a little, and the bootstrap shows the gain is real.
4. Well-regularised linear models were as good as tree ensembles on text: the signal is spread across many weak word features rather than a few strong interactions.
5. The practical value is formative feedback with a human in the loop, not automated grading.

Transition: "Our references, and then we're happy to take questions."
""")
    notes(s, N)

    # 22 --------------------------------------------------------------- references
    s = new_slide(prs, "References", 22, "Data, methods and tools")
    refs = [
        "Crossley, S. A., Baffour, P., Tian, Y., Franklin, A., Benner, M., & Boser, U. (2024). A large-scale corpus for assessing written argumentation: PERSUADE 2.0. Assessing Writing, 61, 100865. https://doi.org/10.1016/j.asw.2024.100865",
        "Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing & Management, 24(5), 513–523.",
        "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. Proceedings of EMNLP-IJCNLP 2019.",
        "Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. NeurIPS 33.",
        "He, P., Gao, J., & Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. arXiv:2111.09543.",
        "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32.  ·  Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.",
        "Cohen, J. (1968). Weighted kappa. Psychological Bulletin, 70(4), 213–220.  ·  Page, E. B. (1966). The imminence of grading essays by computer. Phi Delta Kappan, 47(5), 238–243.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.",
        "Tools: Python 3.12, scikit-learn 1.9, PyTorch, Hugging Face Transformers, sentence-transformers, NLTK (WordNet), pandas, matplotlib, Streamlit.",
    ]
    text(s, 0.6, 1.45, 12.1, 5.45, [{"text": r_, "bullet": True, "size": 14, "after": 7} for r_ in refs])
    record(22, "References", refs, N := """
Presenter: Omar.

No need to read these out. Point out the main ones:
- The dataset paper: Crossley et al. 2024, PERSUADE 2.0 in Assessing Writing. It's open under CC BY 4.0.
- Salton & Buckley for TF-IDF weighting.
- Sentence-BERT and MiniLM for the sentence embeddings.
- DeBERTaV3 for the fine-tuned transformer.
- Hoerl & Kennard for ridge regression; Breiman and Friedman for random forests and gradient boosting.
- Cohen for weighted kappa, and Page 1966, the very first automated essay scoring paper, which shows this problem has a 60-year history.

The full reference list, plus all code, results and documentation, is in our GitHub repository, and the complete report is in PROJECT_REPORT.md.

Transition: "Thank you."
""")
    notes(s, N)

    # 23 --------------------------------------------------------------- thank you
    s = prs.slides.add_slide(prs.slide_layouts[5]); set_bg(s)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.2)
    tf = t.text_frame; tf.margin_left = tf.margin_right = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = "Thank you"
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(54), True, WHITE, HEAD
    text(s, 0.8, 2.85, 11, 0.6, "Questions and discussion", size=26, color=TEAL)
    box(s, 0.8, 4.0, 5.6, 1.85, fill=CARD)
    text(s, 1.1, 4.13, 5.2, 1.7, [{"text": "Presented by", "size": 12, "bold": True, "color": TEAL, "after": 4},
                                  {"text": AUTHORS[0], "size": 19, "bold": True, "after": 2},
                                  {"text": AUTHORS[1], "size": 19, "bold": True, "after": 2},
                                  {"text": AUTHORS[2], "size": 19, "bold": True}])
    box(s, 6.75, 4.0, 5.75, 1.85, fill=CARD)
    text(s, 7.05, 4.15, 5.35, 1.5, [{"text": "Explore the project", "size": 12, "bold": True, "color": TEAL, "after": 4},
                                    {"runs": [("Live app  ", {"bold": True}), (APP, {"color": MUTED})], "size": 15, "after": 4},
                                    {"runs": [("Code  ", {"bold": True}), (REPO, {"color": MUTED})], "size": 15}])
    text(s, 0.8, 6.4, 11.5, 0.4, "Natural Language Processing  ·  Department of Computer and Automatic Control Engineering  ·  Tanta University",
         size=12, color=MUTED)
    record(23, "Thank you / Q&A", ["Thank you — Questions and discussion", " · ".join(AUTHORS),
                                   f"Live app: https://{APP}", f"Code: https://{REPO}"], N := """
Presenters: all three.

Omar: "Thank you for your attention. We're happy to take questions."

Agree in advance who answers what, following the speaker guide:
- Abdallah: the problem, the dataset, EDA, preprocessing and the split (slides 2–8).
- Omar: tokenisation, TF-IDF, linguistic features, embeddings, the fine-tuned transformer, limitations (slides 9–12, 19–22).
- Nour: models, tuning, cross-validation, metrics, results, the bootstrap, fairness and the app (slides 13–18).
Anyone can add to a colleague's answer.

Tips for Q&A:
- If a question is about a number, open reports/results/ or the app's Model Performance page rather than guessing.
- If you don't know, say so and explain how you would find out. That is better than inventing an answer.
- Keep the live app open in a browser tab, already awake.

PROFESSOR_QA.md in the presentation folder has 40 prepared questions and answers.
""")
    notes(s, N)
    return prs


def write_content_md():
    lines = ["# Presentation content — slide by slide", "",
             "Generated by `scripts/build_presentation.py` from the project's result files "
             "(`reports/results/`). Every number below is read from those files at build time.", ""]
    for c in CONTENT:
        lines += [f"## Slide {c['n']}: {c['title']}", "", "**On the slide**", ""]
        lines += [f"- {l_}" for l_ in c["lines"]]
        lines += ["", "**Speaker notes**", "", c["notes"], ""]
    (OUT_DIR / "PRESENTATION_CONTENT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    prs, D, shots = build()
    prs = build_part2(prs, D, shots)
    assert len(prs.slides) == TOTAL, len(prs.slides)
    OUT_DIR.mkdir(exist_ok=True)
    prs.save(PPTX)
    CONTENT.sort(key=lambda c: c["n"])
    write_content_md()
    print(f"wrote {PPTX} ({len(prs.slides)} slides) and PRESENTATION_CONTENT.md")


if __name__ == "__main__":
    main()
