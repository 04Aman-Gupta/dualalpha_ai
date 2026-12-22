import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether, HRFlowable, NextPageTemplate
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

BASE_DIR = r"C:\Users\VICTUS\.gemini\antigravity\scratch\dualalpha_ai"
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUT_PDF = os.path.join(BASE_DIR, "DualAlpha_AI_v2_Novel_Research_Proposal.pdf")

# Register DejaVuSans (excellent Unicode & math glyph coverage in ReportLab)
import matplotlib as _mpl
MPL_TTF = os.path.join(_mpl.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", os.path.join(MPL_TTF, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", os.path.join(MPL_TTF, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVI", os.path.join(MPL_TTF, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DVBI", os.path.join(MPL_TTF, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVBI")

# Color Palette
NAVY     = colors.HexColor("#0F2744")
STEEL    = colors.HexColor("#2B5B84")
BLUE_LT  = colors.HexColor("#EEF4FA")
BLUE_BD  = colors.HexColor("#A7C2DC")
TEAL     = colors.HexColor("#0D7A67")
TEAL_LT  = colors.HexColor("#E8F6F3")
TEAL_BD  = colors.HexColor("#84C6B9")
AMBER    = colors.HexColor("#B45309")
AMBER_LT = colors.HexColor("#FEF5E7")
AMBER_BD = colors.HexColor("#E5B87A")
RED_ACC  = colors.HexColor("#B91C1C")
RED_LT   = colors.HexColor("#FDF0F0")
SLATE    = colors.HexColor("#475569")
BODY_TXT = colors.HexColor("#1E293B")
MUTED    = colors.HexColor("#64748B")
ROW_ALT  = colors.HexColor("#F8FAFC")
BORDER   = colors.HexColor("#CBD5E1")
WHITE    = colors.white

PAGE_W, PAGE_H = A4
LM, RM, TM, BM = 16 * mm, 16 * mm, 15.5 * mm, 14.5 * mm
CONTENT_W = PAGE_W - LM - RM  # ~178 mm


# Styles
def make_styles():
    s = {}
    s["cover_tag"] = ParagraphStyle(
        "cover_tag", fontName="DVB", fontSize=8.0, leading=10.5,
        textColor=TEAL, alignment=TA_CENTER, spaceAfter=4
    )
    s["cover_title"] = ParagraphStyle(
        "cover_title", fontName="DVB", fontSize=33, leading=38,
        textColor=NAVY, alignment=TA_CENTER, spaceAfter=8
    )
    s["cover_sub"] = ParagraphStyle(
        "cover_sub", fontName="DV", fontSize=11.6, leading=16.5,
        textColor=SLATE, alignment=TA_CENTER, spaceAfter=12
    )
    s["cover_quote"] = ParagraphStyle(
        "cover_quote", fontName="DVB", fontSize=10.0, leading=14.0,
        textColor=NAVY, alignment=TA_CENTER, spaceBefore=6, spaceAfter=8
    )
    s["cover_meta"] = ParagraphStyle(
        "cover_meta", fontName="DV", fontSize=8.6, leading=13.2,
        textColor=MUTED, alignment=TA_CENTER
    )
    s["h1"] = ParagraphStyle(
        "h1", fontName="DVB", fontSize=13.6, leading=17.0,
        textColor=NAVY, spaceBefore=4, spaceAfter=3.5, keepWithNext=True
    )
    s["h2"] = ParagraphStyle(
        "h2", fontName="DVB", fontSize=9.4, leading=12.4,
        textColor=STEEL, spaceBefore=5.5, spaceAfter=2.2, keepWithNext=True
    )
    s["h2_teal"] = ParagraphStyle(
        "h2_teal", fontName="DVB", fontSize=9.4, leading=12.4,
        textColor=TEAL, spaceBefore=5.5, spaceAfter=2.2, keepWithNext=True
    )
    s["body"] = ParagraphStyle(
        "body", fontName="DV", fontSize=7.55, leading=10.7,
        textColor=BODY_TXT, alignment=TA_JUSTIFY, spaceAfter=3.2
    )
    s["body_left"] = ParagraphStyle(
        "body_left", fontName="DV", fontSize=7.45, leading=10.4,
        textColor=BODY_TXT, alignment=TA_LEFT, spaceAfter=2.5
    )
    s["bullet"] = ParagraphStyle(
        "bullet", fontName="DV", fontSize=7.35, leading=10.3,
        textColor=BODY_TXT, leftIndent=11, firstLineIndent=-7.5, spaceAfter=2.0
    )
    s["th"] = ParagraphStyle(
        "th", fontName="DVB", fontSize=6.9, leading=8.9,
        textColor=WHITE, alignment=TA_LEFT
    )
    s["td"] = ParagraphStyle(
        "td", fontName="DV", fontSize=6.7, leading=8.85,
        textColor=BODY_TXT, alignment=TA_LEFT
    )
    s["td_b"] = ParagraphStyle(
        "td_b", fontName="DVB", fontSize=6.7, leading=8.85,
        textColor=NAVY, alignment=TA_LEFT
    )
    s["td_teal"] = ParagraphStyle(
        "td_teal", fontName="DVB", fontSize=6.7, leading=8.85,
        textColor=TEAL, alignment=TA_LEFT
    )
    s["td_red"] = ParagraphStyle(
        "td_red", fontName="DVB", fontSize=6.7, leading=8.85,
        textColor=RED_ACC, alignment=TA_LEFT
    )
    s["callout"] = ParagraphStyle(
        "callout", fontName="DV", fontSize=7.25, leading=10.1,
        textColor=BODY_TXT, alignment=TA_LEFT
    )
    s["caption"] = ParagraphStyle(
        "caption", fontName="DVI", fontSize=6.65, leading=8.7,
        textColor=MUTED, alignment=TA_CENTER, spaceBefore=1.5, spaceAfter=4.0
    )
    s["eq_label"] = ParagraphStyle(
        "eq_label", fontName="DVB", fontSize=7.1, leading=9.1,
        textColor=STEEL, spaceBefore=2.5, spaceAfter=1.2, keepWithNext=True
    )
    s["ref"] = ParagraphStyle(
        "ref", fontName="DV", fontSize=7.0, leading=9.6,
        textColor=BODY_TXT, leftIndent=13, firstLineIndent=-13, spaceAfter=2.8
    )
    return s


ST = make_styles()


def scaled_img(filename, width_mm=None, max_h_mm=None):
    path = os.path.join(FIG_DIR, filename)
    with PILImage.open(path) as im:
        iw, ih = im.size
    aspect = ih / iw
    w = (width_mm * mm) if width_mm else CONTENT_W
    h = w * aspect
    if max_h_mm and h > max_h_mm * mm:
        h = max_h_mm * mm
        w = h / aspect
    return Image(path, width=w, height=h)


def callout_box(title, html_body, bg=TEAL_LT, bd=TEAL, title_col="#0D7A67", width=CONTENT_W):
    inner = Paragraph(f'<b><font color="{title_col}">{title}</font></b><br/>{html_body}', ST["callout"])
    t = Table([[inner]], colWidths=[width])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, bd),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
    ]))
    return t


def eq_block(label, filename, width_mm=168, eq_num=""):
    img = scaled_img(filename, width_mm=width_mm)
    right = Paragraph(f"<b>{eq_num}</b>", ParagraphStyle("eqn", fontName="DVB", fontSize=7.4, textColor=SLATE, alignment=TA_RIGHT))
    t = Table([[img, right]], colWidths=[CONTENT_W - 14 * mm, 14 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F9FC")),
        ("BOX", (0, 0), (-1, -1), 0.55, BLUE_BD),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return KeepTogether([Paragraph(label, ST["eq_label"]), t, Spacer(1, 3.5)])


def styled_table(headers, rows, col_widths_mm, header_bg=NAVY, pad_v=4.0, font_key="td", col_aligns=None):
    data = [[Paragraph(h, ST["th"]) for h in headers]]
    for r in rows:
        data.append([c if isinstance(c, Paragraph) else Paragraph(c, ST[font_key]) for c in r])
    t = Table(data, colWidths=[w * mm for w in col_widths_mm], repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            cmds.append(("BACKGROUND", (0, i), (-1, i), ROW_ALT))
    if col_aligns:
        for idx, al in enumerate(col_aligns):
            cmds.append(("ALIGN", (idx, 0), (idx, -1), al))
    t.setStyle(TableStyle(cmds))
    return t


def bullet(text):
    return Paragraph(f"• &nbsp;{text}", ST["bullet"])


def sec_header(num, title, accent=TEAL):
    tbl = Table(
        [[Paragraph(f'<font color="#0D7A67">{num}</font>&nbsp;&nbsp;{title}', ST["h1"])]],
        colWidths=[CONTENT_W]
    )
    tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 1.4, accent),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return tbl


# Page chrome
def cover_bg(canvas, doc):
    canvas.saveState()
    # Top accent bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 9 * mm, PAGE_W, 9 * mm, stroke=0, fill=1)
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 11.2 * mm, PAGE_W, 2.2 * mm, stroke=0, fill=1)
    # Subtle footer line
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(LM, 13 * mm, PAGE_W - RM, 13 * mm)
    canvas.setFont("DV", 7.4)
    canvas.setFillColor(MUTED)
    canvas.drawString(LM, 8.8 * mm, "DualAlpha AI v2.0  |  Novelty-Upgraded Research Proposal")
    canvas.drawRightString(PAGE_W - RM, 8.8 * mm, "Page 1")
    canvas.restoreState()


def inner_bg(canvas, doc):
    canvas.saveState()
    # Slim top line + running header
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.55)
    canvas.line(LM, PAGE_H - 12.2 * mm, PAGE_W - RM, PAGE_H - 12.2 * mm)
    canvas.setFillColor(TEAL)
    canvas.rect(LM, PAGE_H - 12.2 * mm, 24 * mm, 1.3 * mm, stroke=0, fill=1)
    canvas.setFont("DVB", 7.0)
    canvas.setFillColor(NAVY)
    canvas.drawString(LM, PAGE_H - 9.8 * mm, "DUALALPHA AI v2.0")
    canvas.setFont("DV", 6.9)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(PAGE_W - RM, PAGE_H - 9.8 * mm, "Decay- & Conflict-Aware Evidential Equity Research Framework")
    # Footer
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.55)
    canvas.line(LM, 12.5 * mm, PAGE_W - RM, 12.5 * mm)
    canvas.setFont("DV", 7.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(LM, 8.4 * mm, "DualAlpha AI v2.0  |  Novelty-Upgraded Research Proposal (Dec 2026)")
    canvas.drawRightString(PAGE_W - RM, 8.4 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    doc = BaseDocTemplate(
        OUT_PDF, pagesize=A4,
        leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
        title="DualAlpha AI v2.0 — Novelty-Upgraded Research Proposal",
        author="DualAlpha AI Research Proposal"
    )
    frame_cover = Frame(LM, BM, CONTENT_W, PAGE_H - TM - BM, id="cover", topPadding=6, bottomPadding=4)
    frame_inner = Frame(LM, BM, CONTENT_W, PAGE_H - TM - BM, id="inner", topPadding=3, bottomPadding=2)
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[frame_cover], onPage=cover_bg),
        PageTemplate(id="Inner", frames=[frame_inner], onPage=inner_bg),
    ])

    story = []

    # =========================================================================
    # PAGE 1 — COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 18 * mm))
    pill = Table(
        [[Paragraph("RESEARCH PROPOSAL  •  VERSION 2.0  (NOVELTY-UPGRADED ARCHITECTURE)", ST["cover_tag"])]],
        colWidths=[132 * mm]
    )
    pill.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TEAL_LT),
        ("BOX", (0, 0), (-1, -1), 0.8, TEAL_BD),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    pill.hAlign = "CENTER"
    story.append(pill)
    story.append(Spacer(1, 10 * mm))

    story.append(Paragraph("DualAlpha AI <font color='#0D7A67'>v2.0</font>", ST["cover_title"]))
    story.append(Paragraph(
        "Decay- and Conflict-Aware Evidential Fusion with Citation-Grounded<br/>"
        "Distributional Valuation for Leakage-Audited Equity Research &amp; Trading",
        ST["cover_sub"]
    ))
    story.append(Spacer(1, 6 * mm))

    # 3-Pillar Architecture Cards (matching & elevating original cover visual)
    c1 = Paragraph(
        "<font size='7.4' color='#2B5B84'><b>SLOW TIMESCALE  •  STAGE 1</b></font><br/><br/>"
        "<font size='12.5' color='#0F2744'><b>DuraFund v2</b></font><br/><br/>"
        "<font size='7.8' color='#475569'>Point-in-Time Hybrid RAG,<br/>Citation-Grounded Distributional DCF<br/>&amp; Moat/Event Evidence Opinions</font>",
        ParagraphStyle("cc1", fontName="DV", alignment=TA_CENTER, leading=11.5)
    )
    c2 = Paragraph(
        "<font size='7.4' color='#B45309'><b>FAST TIMESCALE  •  STAGE 2</b></font><br/><br/>"
        "<font size='12.5' color='#0F2744'><b>TradeSense v2</b></font><br/><br/>"
        "<font size='7.8' color='#475569'>LightGBM / LSTM / PatchTST,<br/>Online Conformal Return Bounds<br/>&amp; Cost-Aware Selective Sizing</font>",
        ParagraphStyle("cc2", fontName="DV", alignment=TA_CENTER, leading=11.5)
    )
    grid_top = Table([[c1, "", c2]], colWidths=[85 * mm, 6 * mm, 85 * mm])
    grid_top.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), BLUE_LT),
        ("BOX", (0, 0), (0, 0), 1.0, BLUE_BD),
        ("LINEABOVE", (0, 0), (0, 0), 3.0, STEEL),
        ("BACKGROUND", (2, 0), (2, 0), AMBER_LT),
        ("BOX", (2, 0), (2, 0), 1.0, AMBER_BD),
        ("LINEABOVE", (2, 0), (2, 0), 3.0, AMBER),
        ("TOPPADDING", (0, 0), (-1, -1), 15),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 15),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(grid_top)
    story.append(Spacer(1, 5.5 * mm))

    mid = Paragraph(
        "<font size='7.8' color='#0D7A67'><b>CORE NOVELTY  •  CONTRIBUTION C1</b></font><br/><br/>"
        "<font size='12.2' color='#0F2744'><b>DECAF — Decay- &amp; Conflict-Aware Evidential Adaptive Fusion</b></font><br/><br/>"
        "<font size='8.2' color='#334155'>Replaces v1.0 Softmax weighting with Subjective Logic beliefs (Σb<sub>k</sub> + u = 1), modality-specific<br/>"
        "information-decay kernels, asymmetric conflict discounting, regime-isolated gating, and explicit abstention.</font>",
        ParagraphStyle("cm", fontName="DV", alignment=TA_CENTER, leading=12.0)
    )
    grid_mid = Table([[mid]], colWidths=[176 * mm])
    grid_mid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TEAL_LT),
        ("BOX", (0, 0), (-1, -1), 1.1, TEAL_BD),
        ("LINEBEFORE", (0, 0), (0, -1), 4.0, TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(grid_mid)
    story.append(Spacer(1, 12 * mm))

    # 3 contribution badges
    badges = Table([[
        Paragraph("<b>C1 • Algorithmic</b><br/><font size='7.4' color='#475569'>Mixed-Frequency Evidential<br/>Decay &amp; Conflict Fusion</font>",
                  ParagraphStyle("b1", fontName="DVB", fontSize=8.0, leading=11, textColor=NAVY, alignment=TA_CENTER)),
        Paragraph("<b>C2 • Valuation + RAG</b><br/><font size='7.4' color='#475569'>Citation-Grounded<br/>Distributional DCF</font>",
                  ParagraphStyle("b2", fontName="DVB", fontSize=8.0, leading=11, textColor=NAVY, alignment=TA_CENTER)),
        Paragraph("<b>C3 • Evaluation Rigor</b><br/><font size='7.4' color='#475569'>Leakage-Audited Benchmark<br/>&amp; Counterfactual Faithfulness</font>",
                  ParagraphStyle("b3", fontName="DVB", fontSize=8.0, leading=11, textColor=NAVY, alignment=TA_CENTER)),
    ]], colWidths=[58.6 * mm, 58.6 * mm, 58.6 * mm])
    badges.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ROW_ALT),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(badges)
    story.append(Spacer(1, 11 * mm))

    story.append(HRFlowable(width="55%", thickness=1.0, color=TEAL_BD, hAlign="CENTER"))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "From static weighted scores to calibrated, time-decaying, leakage-audited investment decisions.",
        ST["cover_quote"]
    ))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph(
        "Updated Methodology, Literature Gap Analysis (2024–2026), Mathematical Formulation,<br/>"
        "Counterfactual &amp; Leakage-Audit Protocol, Experimental Matrix (E0–E10), and 6-Month Roadmap<br/><br/>"
        "<font color='#0F2744'><b>Target Venues:</b></font>  ICAIF  •  KDD Applied Data Science  •  ACL/EMNLP FinNLP  •  NeurIPS/AAAI Workshops  •  IEEE TKDE<br/>"
        "<font color='#0F2744'><b>Revision Date:</b></font>  December 2026",
        ST["cover_meta"]
    ))

    story.append(NextPageTemplate("Inner"))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2 — EXECUTIVE SUMMARY & v1.0 -> v2.0 TRANSFORMATION
    # =========================================================================
    story.append(sec_header("1.", "Executive Summary &amp; Upgrade from DualAlpha AI v1.0"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "A systematic audit of 2024–2026 multimodal financial AI research shows that <b>DualAlpha AI v1.0</b>—a two-stage "
        "fundamental + RAG + deep-learning pipeline linked by Softmax gating (<i>ECAF</i>)—is a strong engineering blueprint "
        "but lacks sufficient peer-review novelty on its own. Existing frameworks already combine LLM filing analysis, hybrid "
        "RAG, gated multimodal fusion, and uncertainty-calibrated abstention. <b>DualAlpha AI v2.0</b> directly resolves the "
        "five methodological weaknesses exposed by that audit and establishes <b>three sharply defined, testable research "
        "contributions</b> spanning algorithmic fusion, distributional valuation, and leakage-audited evaluation.",
        ST["body"]
    ))

    story.append(Spacer(1, 2))
    story.append(callout_box(
        "Revised Research Aim (v2.0)",
        "To design, mathematically formulate, and rigorously audit a <b>mixed-frequency, decay- and conflict-aware evidential "
        "fusion framework</b> (DECAF) that links citation-grounded distributional intrinsic valuation (<i>DuraFund v2</i>) with "
        "online-conformal short-horizon execution (<i>TradeSense v2</i>), proving via counterfactual interventions and "
        "entity-anonymized holdouts when and why adaptive evidence reliability improves net risk-adjusted decisions.",
        bg=TEAL_LT, bd=TEAL, title_col="#0D7A67"
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("1.1  What Changed: v1.0 → v2.0 Transformation Matrix", ST["h2"]))
    trans_rows = [
        [Paragraph("<b>Fusion Mechanism</b>", ST["td_b"]),
         Paragraph("Softmax gating: w<sub>t</sub> = Softmax(g<sub>θ</sub>(X<sub>t</sub>)), S<sub>t</sub> = Σw<sub>i,t</sub>z<sub>i,t</sub>. Forced Σw<sub>i</sub> = 1; no abstention.", ST["td"]),
         Paragraph("<b>DECAF:</b> Subjective Logic Dirichlet opinions (Σb<sub>k</sub> + u = 1), decay kernels, asymmetric conflict discounting &amp; explicit abstention mass u<sub>t</sub>.", ST["td_teal"]),
        ],
        [Paragraph("<b>Gate Inputs</b>", ST["td_b"]),
         Paragraph("All signals + metadata fed together into g<sub>θ</sub> (feature–gate circularity).", ST["td"]),
         Paragraph("<b>Regime-isolated gate:</b> Macro/vol/liquidity state enters <i>only</i> the reliability gate, following RG-ResMoE (2026) stability findings.", ST["td"]),
        ],
        [Paragraph("<b>Horizon Alignment</b>", ST["td_b"]),
         Paragraph("Linearly sums 5-year DCF/moat scores with 5-day RSI &amp; LSTM return forecasts.", ST["td"]),
         Paragraph("<b>Two-timescale separation:</b> Slow structural belief envelope (<i>DuraFund v2</i>) vs. fast conformal timing &amp; sizing policy (<i>TradeSense v2</i>).", ST["td"]),
        ],
        [Paragraph("<b>DCF &amp; RAG Link</b>", ST["td_b"]),
         Paragraph("Disconnected static scores (DCF score, Moat score, RAG QA text).", ST["td"]),
         Paragraph("<b>CG-DCF (C2):</b> Retrieved passages update parameter distributions (μ<sub>g</sub>, σ<sub>g</sub>, margin, T<sub>moat</sub>, WACC) → Monte Carlo P(IV) + Sobol provenance.", ST["td_teal"]),
        ],
        [Paragraph("<b>Risk &amp; Sizing</b>", ST["td_b"]),
         Paragraph("Heuristic BUY / WAIT / EXIT rules with ad-hoc technical stop-losses.", ST["td"]),
         Paragraph("<b>Online Conformal Inference</b> bounds [L<sub>t</sub>, U<sub>t</sub>] + CVaR/Kelly sizing gated by u<sub>fused</sub> and round-trip transaction costs c<sub>rt</sub>.", ST["td"]),
        ],
        [Paragraph("<b>Leakage Audit</b>", ST["td_b"]),
         Paragraph("RAG timestamp filter only; recommends commercial Gemini/GPT APIs.", ST["td"]),
         Paragraph("<b>Open-weight PiT models + entity/date anonymization audit</b> quantifying exact Memorization Gap (ΔSharpe) + post-cutoff holdout.", ST["td_red"]),
        ],
        [Paragraph("<b>Explainability Proof</b>", ST["td_b"]),
         Paragraph("Displays learned gating weights as post-hoc explanations.", ST["td"]),
         Paragraph("<b>4 counterfactual intervention tests</b> (staleness aging, conflict injection, retrieval noise, guidance flip) with monotonicity metrics.", ST["td"]),
        ],
        [Paragraph("<b>Baselines &amp; Scope</b>", ST["td_b"]),
         Paragraph("E1–E7 missing passive, tabular &amp; SOTA fusion baselines; includes UI/Docker.", ST["td"]),
         Paragraph("<b>E0–E10:</b> Adds Index, LightGBM, MSGCA, Softmax ECAF, FinAbstain-style baseline; trims UI/Docker to focus on theory &amp; paper.", ST["td"]),
        ],
    ]
    story.append(styled_table(
        ["Dimension", "Original DualAlpha AI (v1.0)", "Novelty-Upgraded DualAlpha AI (v2.0)"],
        trans_rows, [31, 68, 77], header_bg=NAVY, pad_v=4.0
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("1.2  Upgraded Design Principles", ST["h2"]))
    story.append(bullet("<b>Evidential, Not Forced:</b> Missing, stale, or contradictory evidence must convert into <i>epistemic uncertainty mass</i> u<sub>t</sub> (abstention), never forced directional conviction."))
    story.append(bullet("<b>Timescale-Consistent:</b> Slow filing-driven beliefs and fast daily price signals interact through explicit decay kernels and risk-constrained sizing, never naive flat addition."))
    story.append(bullet("<b>Provenance-Bound Valuation:</b> Qualitative disclosures must alter traceable, quantitative valuation parameters—every shift in intrinsic-value uncertainty maps back to source document pages."))
    story.append(bullet("<b>Memorization-Audited Point-in-Time:</b> Timestamp filtering is necessary but insufficient; every historical claim is paired with an entity-anonymized or strictly post-cutoff leakage test."))
    story.append(bullet("<b>Counterfactually Faithful:</b> Explanations are validated by causal perturbations of input evidence—not merely asserting that attention or softmax weights reflect causality."))
    story.append(bullet("<b>Cost- &amp; Negative-Result Honest:</b> Trades clear realistic brokerage, taxes (e.g., STT), and slippage; null or regime-specific findings are reported transparently alongside gains."))

    story.append(Spacer(1, 4))
    story.append(callout_box(
        "Target Market Differentiator (Recommended Scope)",
        "While the framework is market-agnostic, evaluation prioritizes <b>Indian equities (NSE/BSE)</b>—leveraging ROCE/Ind-AS annual reports, "
        "exchange-timestamped filings, concall transcripts, survivorship-bias-free constituents, and realistic Indian STT/brokerage costs. "
        "Because existing PiT financial RAG benchmarks are overwhelmingly US SEC-centric, a clean Indian PiT multimodal benchmark serves as an "
        "additional publishable community artifact (optional US S&amp;P 100 subset included for cross-market comparison).",
        bg=BLUE_LT, bd=STEEL, title_col="#2B5B84"
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3 — LITERATURE POSITIONING & THREE DEFENSIBLE CONTRIBUTIONS
    # =========================================================================
    story.append(sec_header("2.", "Literature Positioning &amp; Novelty Gap Analysis (2024–2026)"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "A core discipline of v2.0 is claiming novelty <i>strictly</i> against verified, state-of-the-art prior art rather than "
        "weak heuristic baselines. Table 2 maps the closest 2024–2026 frameworks and isolates the exact unaddressed gap "
        "targeted by DualAlpha AI v2.0.",
        ST["body"]
    ))
    story.append(Spacer(1, 2))

    lit_rows = [
        [Paragraph("<b>MarketSenseAI 2.0</b><br/><font size='6.4' color='#64748B'>Fatouros et al., 2025<br/>arXiv:2502.00415</font>", ST["td"]),
         Paragraph("Multi-agent LLM stock analysis: CoA fundamentals (10-K/10-Q), News, Price Dynamics, Macro RAG.", ST["td"]),
         Paragraph("No differentiable evidential fusion; no decay kernels or distributional DCF; LLM prompting only; US SEC-focused.", ST["td"])],
        [Paragraph("<b>TradingAgents / FinRobot</b><br/><font size='6.4' color='#64748B'>2024–2025</font>", ST["td"]),
         Paragraph("Role-based LLM firm workflows (bull/bear debate, risk manager, code-backed tools).", ST["td"]),
         Paragraph("Orchestration architecture without formal uncertainty calibration, mixed-frequency decay, or counterfactual gating proofs.", ST["td"])],
        [Paragraph("<b>MSGCA</b><br/><font size='6.4' color='#64748B'>Zong et al., 2024<br/>arXiv:2406.06594</font>", ST["td"]),
         Paragraph("Gated cross-attention fusing indicators, dynamic text &amp; relational graphs under conflict.", ST["td"]),
         Paragraph("Fixed/non-evidential fusion without explicit abstention mass u<sub>t</sub>, document aging decay, or distributional valuation.", ST["td"])],
        [Paragraph("<b>RG-ResMoE &amp; MoE-Vol</b><br/><font size='6.4' color='#64748B'>arXiv:2608.12251 (2026)<br/>arXiv:2508.02686 (2025)</font>", ST["td"]),
         Paragraph("Regime-gated residual MoE; proves regime variables belong strictly in the gating path.", ST["td"]),
         Paragraph("Time-series/volatility only—does not integrate RAG disclosures, evidence staleness, or semantic conflict across filings.", ST["td"])],
        [Paragraph("<b>Discounted Belief Fusion</b><br/><font size='6.4' color='#64748B'>Bezirganyan et al., AISTATS 2025<br/>arXiv:2412.18024</font>", ST["td"]),
         Paragraph("Order-invariant evidential belief fusion with symmetric conflict-based discounting.", ST["td"]),
         Paragraph("General vision/text classification—no mixed-frequency asymmetric decay (fresh news vs. stale 10-K) or economic cost-aware sizing.", ST["td"])],
        [Paragraph("<b>TempFinRAG</b><br/><font size='6.4' color='#64748B'>MDPI, 2025–2026</font>", ST["td"]),
         Paragraph("PiT multimodal financial RAG over SEC filings, tables, XBRL with temporal verifier.", ST["td"]),
         Paragraph("QA-only system; does not couple retrieved citations into distributional DCF or quantitative trading/risk decisions.", ST["td"])],
        [Paragraph("<b>FinAbstain</b><br/><font size='6.4' color='#64748B'>Torres et al., July 2026<br/>arXiv:2607.24875</font>", ST["td"]),
         Paragraph("<b>Closest competitor.</b> PiT multimodal RAG, role-separated agents, hybrid uncertainty + conformal abstention.", ST["td"]),
         Paragraph("Prompt-based multi-agent abstention; lacks differentiable end-to-end mixed-frequency decay fusion, CG-DCF, &amp; CVaR cost-aware sizing.", ST["td"])],
        [Paragraph("<b>Look-Ahead-Bench &amp;<br/>Profit Mirage</b><br/><font size='6.4' color='#64748B'>arXiv:2601.13770 (2026)<br/>arXiv:2510.07920 (2025)</font>", ST["td"]),
         Paragraph("Quantifies parametric LLM memorization &amp; alpha collapse (50–60% Sharpe drop); counterfactual audits.", ST["td"]),
         Paragraph("Audits LLM agents/QA broadly—does not test evidential fusion gate faithfulness under staleness &amp; conflict interventions.", ST["td"])],
        [Paragraph("<b>DualAlpha AI v2.0<br/>(This Proposal)</b>", ST["td_teal"]),
         Paragraph("<b>DECAF</b> (evidential + decay + asymmetric conflict + regime-isolated gate) + <b>CG-DCF</b> + <b>conformal cost-aware sizing</b> + <b>anonymized/counterfactual audit</b>.", ST["td_teal"]),
         Paragraph("<b>Direct synthesis gap:</b> End-to-end mixed-frequency evidential fusion tied to distributional valuation, verified under real costs &amp; memorization controls.", ST["td_teal"])],
    ]
    story.append(styled_table(
        ["Framework / Paper", "Core Capability", "Gap Addressed by DualAlpha AI v2.0"],
        lit_rows, [40, 66, 72], header_bg=NAVY, pad_v=2.5
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("2.1  Three Defensible Research Contributions", ST["h2_teal"]))
    contrib_rows = [
        [Paragraph("<b>C1</b>", ST["td_teal"]),
         Paragraph("<b>DECAF: Mixed-Frequency, Decay- and Conflict-Aware Evidential Adaptive Fusion</b><br/>"
                   "A differentiable fusion layer extending Subjective Logic / DBF with (i) learned modality-specific exponential decay "
                   "kernels that convert aging evidence directly into vacuous uncertainty mass u<sub>m,t</sub>, (ii) <i>asymmetric</i> "
                   "directional conflict discounting (fresh material risk overrides stale fundamentals, never the reverse), and "
                   "(iii) regime-isolated gating producing explicit open-set abstention mass u<sup>fused</sup><sub>t</sub>.", ST["td"]),
         Paragraph("Direct delta over<br/>Softmax ECAF, MSGCA,<br/>DBF &amp; FinAbstain", ST["td_b"])],
        [Paragraph("<b>C2</b>", ST["td_teal"]),
         Paragraph("<b>Citation-Grounded Distributional DCF (CG-DCF) with Provenance Attribution</b><br/>"
                   "Replaces disconnected point DCF and moat scores with a structured evidence-to-parameter mapping: retrieved "
                   "corporate-disclosure spans induce auditable shifts over growth, margin, moat-fade horizon, and WACC priors, "
                   "yielding a Monte Carlo posterior intrinsic-value distribution P(IV<sub>t</sub> | D<sub>≤t</sub>) with Sobol "
                   "variance attribution pointing to exact document pages.", ST["td"]),
         Paragraph("Direct delta over<br/>TempFinRAG &amp; static<br/>DCF/moat scoring", ST["td_b"])],
        [Paragraph("<b>C3</b>", ST["td_teal"]),
         Paragraph("<b>Leakage-Audited Evaluation &amp; Counterfactual Faithfulness Protocol</b><br/>"
                   "Pairs a point-in-time, survivorship-bias-free equity benchmark (prioritizing under-studied Indian NSE/BSE "
                   "disclosures with realistic STT/brokerage costs) with (i) entity-/date-anonymized memorization gap audits "
                   "(ΔSharpe) and (ii) four quantitative counterfactual perturbation tests verifying monotonic gate behavior "
                   "under staleness, contradiction, retrieval noise, and guidance flips.", ST["td"]),
         Paragraph("Direct delta over<br/>un-audited API backtests<br/>&amp; weight-plot XAI", ST["td_b"])],
    ]
    story.append(styled_table(
        ["ID", "Formal Contribution Statement", "Novelty Anchor"],
        contrib_rows, [11, 130, 37], header_bg=TEAL, pad_v=3.0
    ))

    story.append(Spacer(1, 3))
    story.append(callout_box(
        "Non-Claims &amp; Scientific Honesty",
        "DualAlpha AI v2.0 does <b>not</b> claim novelty for FinBERT sentiment, BM25+FAISS+Cross-Encoder retrieval, LSTM/GRU/PatchTST "
        "architectures, or basic timestamp filtering. These are treated purely as well-established components and controlled baselines. "
        "The scientific contribution rests strictly on <b>C1, C2, and C3</b>—and survives even if certain heavy backbones (e.g., Transformers) "
        "fail to outperform simpler strong baselines (e.g., LightGBM).",
        bg=AMBER_LT, bd=AMBER, title_col="#B45309"
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("2.2  Key Research Questions (RQs)", ST["h2"]))
    story.append(bullet("<b>RQ1 (Fusion):</b> Does evidential decay + asymmetric conflict discounting (DECAF) reduce calibration error (ECE/Brier) and improve net Sharpe/drawdown relative to Softmax ECAF, MSGCA, and FinAbstain-style thresholding?"))
    story.append(bullet("<b>RQ2 (Distributional Valuation):</b> Does propagating citation-grounded DCF parameter uncertainty into DECAF improve downside protection compared to point DCF scores + uncoupled RAG summaries?"))
    story.append(bullet("<b>RQ3 (Faithfulness):</b> Do DECAF's belief and abstention masses respond monotonically and asymmetrically to controlled counterfactual perturbations of document age, conflict, and retrieval quality?"))
    story.append(bullet("<b>RQ4 (Leakage &amp; Regime Robustness):</b> How large is the LLM memorization gap (ΔSharpe) on historical equities, and in which volatility/event regimes does document RAG genuinely add net-of-cost alpha?"))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4 — TWO-TIMESCALE SYSTEM ARCHITECTURE
    # =========================================================================
    story.append(sec_header("3.", "Two-Timescale System Architecture"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "A fundamental flaw in v1.0 was combining slow-moving structural fundamentals (updated quarterly or annually) and "
        "fast-moving daily market indicators inside a single flat weighted sum. DualAlpha AI v2.0 enforces an explicit "
        "<b>two-timescale architecture</b> bridged by <b>DECAF</b>. Slow signals carry longer decay half-lives and act as "
        "structural belief priors (and thesis-break overrides), whereas fast signals adapt daily and govern entry timing, "
        "conformal risk bands, and cost-aware execution.",
        ST["body"]
    ))
    story.append(Spacer(1, 3))
    story.append(scaled_img("fig1_architecture.png", width_mm=174, max_h_mm=91))
    story.append(Paragraph(
        "End-to-end information flow showing hard point-in-time boundaries (top), evidential decay/conflict/regime-isolated fusion (center), "
        "and online conformal execution with explicit abstention and transaction-cost filtering (bottom).",
        ST["caption"]
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("3.1  End-to-End Execution Pipeline (7 Steps)", ST["h2"]))
    pipe_rows = [
        [Paragraph("<b>1</b>", ST["td_b"]), Paragraph("<b>PiT Data Ingestion</b>", ST["td_b"]),
         Paragraph("Align OHLCV, corporate actions, historical constituents (incl. delisted), financial statements, exchange filings, concalls, and news using <i>effective_date</i> (public availability), never fiscal period end.", ST["td"])],
        [Paragraph("<b>2</b>", ST["td_b"]), Paragraph("<b>DuraFund v2 (Slow)</b>", ST["td_b"]),
         Paragraph("Run deterministic ratio engine, PiT Hybrid RAG, structured moat/event extraction (open-weight PiT LLM), and Citation-Grounded Distributional DCF (CG-DCF) to produce P(IV<sub>t</sub> | D<sub>≤t</sub>) and provenance spans.", ST["td"])],
        [Paragraph("<b>3</b>", ST["td_b"]), Paragraph("<b>TradeSense v2 (Fast)</b>", ST["td_b"]),
         Paragraph("Generate technical features and h-day forecasts (h ∈ {5, 20} trading days) from LightGBM, LSTM/GRU, and PatchTST, paired with Adaptive Conformal prediction intervals [L<sub>t</sub>, U<sub>t</sub>].", ST["td"])],
        [Paragraph("<b>4</b>", ST["td_b"]), Paragraph("<b>Opinion Projection</b>", ST["td_b"]),
         Paragraph("Each modality encoder projects its output to a Dirichlet evidence vector e<sub>m,t</sub> ≥ 0 → Subjective Logic opinion ω<sub>m,t</sub> = (b<sub>m,t</sub>, u<sub>m,t</sub>, a<sub>m,t</sub>) over K=3 outcomes {Down, Flat, Up}, tagged with age Δt<sub>m,t</sub> and relevance r<sub>m,t</sub>.", ST["td"])],
        [Paragraph("<b>5</b>", ST["td_b"]), Paragraph("<b>DECAF Fusion Core</b>", ST["td_b"]),
         Paragraph("Apply modality-specific decay kernels γ<sub>m</sub>(Δt<sub>m,t</sub>), asymmetric pairwise conflict discounting, and regime-isolated gating (volatility, drawdown, liquidity only) to emit fused belief b<sup>fused</sup><sub>t</sub> and abstention mass u<sup>fused</sup><sub>t</sub>.", ST["td"])],
        [Paragraph("<b>6</b>", ST["td_b"]), Paragraph("<b>Selective Controller</b>", ST["td_b"]),
         Paragraph("Issue BUY / WAIT (ABSTAIN) / EXIT / SIZE% via CVaR-constrained fractional sizing scaled by (1 − u<sup>fused</sup><sub>t</sub>). Distinguish technical exits from fundamental CG-DCF thesis breaks.", ST["td"])],
        [Paragraph("<b>7</b>", ST["td_b"]), Paragraph("<b>Audit &amp; Evaluation</b>", ST["td_b"]),
         Paragraph("Execute walk-forward backtests net of STT/brokerage/slippage, run ablations E0–E10, measure entity-anonymized Memorization Gap, and score counterfactual faithfulness across four perturbation suites.", ST["td"])],
    ]
    story.append(styled_table(
        ["#", "Pipeline Stage", "Point-in-Time Operation &amp; Output"],
        pipe_rows, [8, 34, 136], header_bg=NAVY, pad_v=2.5
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("3.2  Interface Contract Between Slow and Fast Layers", ST["h2"]))
    iface_rows = [
        [Paragraph("<b>Refresh Cadence</b>", ST["td_b"]),
         Paragraph("Quarterly / Event-driven (filings, concalls, material notices, news)", ST["td"]),
         Paragraph("Daily close (with rolling h = 5-day and 20-day horizons)", ST["td"])],
        [Paragraph("<b>Primary Output Type</b>", ST["td_b"]),
         Paragraph("Distributional prior P(IV<sub>t</sub>), MoS distribution, moat/event opinions, document age Δt<sub>m</sub> &amp; citation spans", ST["td"]),
         Paragraph("Forecast return μ̂<sub>t</sub>, volatility σ̂<sub>t</sub>, online conformal band [L<sub>t</sub>, U<sub>t</sub>], technical opinion ω<sub>tech,t</sub>", ST["td"])],
        [Paragraph("<b>Role Inside DECAF</b>", ST["td_b"]),
         Paragraph("Sets structural conviction &amp; asymmetric thesis-break override; ages smoothly into u<sub>m,t</sub>", ST["td"]),
         Paragraph("Provides short-horizon timing evidence; calibrates entry/stop/size against round-trip cost c<sub>rt</sub>", ST["td"])],
        [Paragraph("<b>Exit Type Triggered</b>", ST["td_b"]),
         Paragraph("<b>Thesis Break Exit</b> (e.g., adverse CG-DCF shift, covenant breach, moat erosion)", ST["td"]),
         Paragraph("<b>Technical / Risk Exit</b> (conformal breach, momentum reversal, volatility spike)", ST["td"])],
    ]
    story.append(styled_table(
        ["Interface Property", "Slow Layer — DuraFund v2", "Fast Layer — TradeSense v2"],
        iface_rows, [32, 75, 71], header_bg=STEEL, pad_v=2.5
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5 — STAGE 1: DURAFUND v2 & CG-DCF (CONTRIBUTION C2)
    # =========================================================================
    story.append(sec_header("4.", "Stage 1 — DuraFund v2: PiT RAG &amp; Distributional Valuation (C2)"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "Stage 1 upgrades corporate document intelligence from disconnected heuristic scores into a <b>strictly point-in-time, "
        "auditable belief generator</b> whose textual evidence directly parameterizes intrinsic-value uncertainty.",
        ST["body"]
    ))

    story.append(Paragraph("4.1  Point-in-Time (PiT) Hybrid RAG Architecture", ST["h2"]))
    story.append(bullet("<b>Hard Temporal Metadata Gate:</b> Every ingested chunk carries <i>(ticker, doc_type, fiscal_period, exchange_timestamp, source_tier, page_no, section_type)</i>. Queries enforce a mandatory pre-retrieval filter <code>exchange_timestamp ≤ t</code> before BM25 or dense search executes—preventing restatement or hindsight leakage."))
    story.append(bullet("<b>Table- &amp; Section-Aware Parsing:</b> Corporate annual reports (10-K / Ind-AS), quarterly results, and concall transcripts are parsed into structural sections (MD&amp;A, Risk Factors, Auditor Notes, Cash Flows, Q&amp;A) keeping tables intact as serialized markdown/JSON with unit metadata."))
    story.append(bullet("<b>Hybrid Retrieval + Neural Reranking:</b> Lexical <b>BM25</b> (critical for exact financial line items, debt figures, and covenants) fused via Reciprocal Rank Fusion (RRF) with dense embeddings in <b>FAISS</b>, followed by a <b>Cross-Encoder reranker</b> yielding calibrated relevance scores r<sub>m,t</sub> ∈ [0, 1]."))
    story.append(bullet("<b>Deterministic Calculation Sandbox:</b> Following best practice (FinRobot / TempFinRAG), LLMs <i>never</i> perform mental arithmetic; all ratios (ROCE, ROE, FCF yield, D/E, margins, YoY growth), CAGR, and DCF discounting run inside verified Python code."))

    story.append(Spacer(1, 3))
    story.append(Paragraph("4.2  Contribution C2 — Citation-Grounded Distributional DCF (CG-DCF)", ST["h2_teal"]))
    story.append(Paragraph(
        "Conventional point DCF is notoriously fragile to single-number assumptions (e.g., 1% shift in WACC or terminal growth). "
        "Rather than keeping RAG and DCF separate, <b>CG-DCF</b> converts retrieved disclosure evidence <b>E<sub>≤t</sub></b> into "
        "<b>structured, bounded shifts Δψ</b> over a baseline quantitative DCF prior ψ<sub>0</sub> estimated purely from historical "
        "trailing financials and sector medians available at time t:",
        ST["body"]
    ))
    story.append(eq_block("Equation (1) — Citation-Grounded Posterior Intrinsic Value &amp; Margin of Safety:", "eq5_cgdcf.png", width_mm=158, eq_num="(1)"))

    cgdcf_rows = [
        [Paragraph("<b>Revenue Growth (μ<sub>g</sub>, σ<sub>g</sub>)</b>", ST["td_b"]),
         Paragraph("Guidance ranges, order-book backlog, capex commissioning, demand warnings in MD&amp;A / concalls.", ST["td"]),
         Paragraph("Shifts mean μ<sub>g</sub> ± bounded Δ<sub>g</sub>; widens σ<sub>g</sub> when management hedges or gives wide bands.", ST["td"])],
        [Paragraph("<b>Operating Margin (μ<sub>OPM</sub>, σ<sub>OPM</sub>)</b>", ST["td_b"]),
         Paragraph("Input-cost inflation, pricing power remarks, product-mix shifts, utilization commentary.", ST["td"]),
         Paragraph("Adjusts 5-year fade path and margin dispersion σ<sub>OPM</sub> proportionally to citation confidence.", ST["td"])],
        [Paragraph("<b>Moat Duration (T<sub>moat</sub>)</b>", ST["td_b"]),
         Paragraph("Switching costs, network effects, brand durability, regulatory licenses, competitive-threat disclosures.", ST["td"]),
         Paragraph("Controls length of excess-ROCE advantage period before fading toward WACC (3–12 yrs).", ST["td"])],
        [Paragraph("<b>Discount Rate Spread (ΔWACC)</b>", ST["td_b"]),
         Paragraph("Debt refinancing risk, covenant stress, auditor emphasis-of-matter, SEBI/SEC/regulatory probes.", ST["td"]),
         Paragraph("Adds positive risk-spread penalty ΔWACC (bps) tied directly to verified risk passages.", ST["td"])],
    ]
    story.append(styled_table(
        ["DCF Parameter ψ", "Mapped Evidence Spans (with Page Citations)", "Distributional Prior Update Δψ(E≤t)"],
        cgdcf_rows, [36, 73, 69], header_bg=TEAL, pad_v=2.5
    ))
    story.append(Spacer(1, 2.0))
    story.append(bullet("<b>Monte Carlo Propagation (N = 2,000 draws):</b> Samples Δψ ~ p(Δψ | E<sub>≤t</sub>) to compute median IV, interquartile range (IQR), and <b>P(MoS<sub>t</sub> &gt; 0)</b>—replacing fragile binary 'undervalued/overvalued' tags."))
    story.append(bullet("<b>Provenance-Linked Sobol Attribution:</b> Variance-based sensitivity decomposition assigns an exact fraction of <i>Var(IV<sub>t</sub>)</i> to each parameter ψ<sub>j</sub> and therefore back to its cited source passages (e.g., <i>'41% of downside valuation variance stems from FY24 MD&amp;A p.48 margin-compression note'</i>)."))
    story.append(bullet("<b>Schema-Constrained Extraction &amp; Consistency Check:</b> An open-weight PiT LLM maps each retrieved passage to JSON tuples <i>(param, direction, magnitude_bin, uncertainty_bin, quote_span, page_no)</i>. Quotes are deterministically verified by substring/entailment match against the retrieved chunk; unverified extractions are dropped into u<sub>DCF</sub>."))

    story.append(Spacer(1, 3))
    story.append(Paragraph("4.3  Structured DuraFund v2 Outputs (Passed to DECAF)", ST["h2"]))
    out1_rows = [
        [Paragraph("<b>Fundamental Quality (ω<sub>fund</sub>)</b>", ST["td_b"]), Paragraph("Profitability, ROCE, cash conversion, leverage &amp; trend ratios → Dirichlet evidence.", ST["td"]), Paragraph("Medium–Slow (t<sub>1/2</sub> ≈ 90–180 d)", ST["td"])],
        [Paragraph("<b>CG-DCF Valuation (ω<sub>dcf</sub>)</b>", ST["td_b"]), Paragraph("Posterior MoS distribution P(IV<sub>t</sub> &gt; P<sub>t</sub>), IQR spread, &amp; Sobol passage attributions.", ST["td"]), Paragraph("Slow (t<sub>1/2</sub> ≈ 90–180 d)", ST["td"])],
        [Paragraph("<b>Competitive Moat (ω<sub>moat</sub>)</b>", ST["td_b"]), Paragraph("Evidential balance of moat-strengthening vs. moat-erosion citations with quote verification.", ST["td"]), Paragraph("Very Slow (t<sub>1/2</sub> ≈ 180–365 d)", ST["td"])],
        [Paragraph("<b>News &amp; Event Risk (ω<sub>news</sub>)</b>", ST["td_b"]), Paragraph("FinBERT / PiT LLM polarity + structured risk events (covenant, probe, guidance cut, recall).", ST["td"]), Paragraph("Fast (t<sub>1/2</sub> ≈ 3–10 d)", ST["td"])],
    ]
    story.append(styled_table(
        ["Modality Stream", "Structured Representation &amp; Verification", "Prior Decay Half-Life Range"],
        out1_rows, [45, 94, 39], header_bg=STEEL, pad_v=2.4
    ))

    story.append(Spacer(1, 2.5))
    story.append(callout_box(
        "Why Open-Weight PiT LLMs Replace Commercial Black-Box APIs for Backtesting",
        "Commercial APIs (e.g., Gemini/GPT) are ideal for live prospective research assistants but <b>cannot</b> guarantee clean historical "
        "backtests because their pre-training cutoffs, RLHF updates, and parametric memorization are opaque. Historical experiments "
        "in v2.0 use <b>pinned open-weight models</b> (e.g., Qwen/Llama/Mistral families) with documented release cutoffs, paired with "
        "mandatory entity/date anonymization checks (Section 7).",
        bg=BLUE_LT, bd=STEEL, title_col="#2B5B84"
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 6 — CORE CONTRIBUTION C1: DECAF MATHEMATICAL FORMULATION
    # =========================================================================
    story.append(sec_header("5.", "Core Contribution C1 — DECAF Fusion Framework"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "<b>DECAF (Decay- and Conflict-Aware Evidential Adaptive Fusion)</b> is the central algorithmic contribution of "
        "DualAlpha AI v2.0. It replaces v1.0's Softmax weighted sum with a <b>differentiable evidential framework</b> "
        "designed specifically for asynchronous, partially stale, and conflicting financial modalities.",
        ST["body"]
    ))

    story.append(Paragraph("5.1  Step 1 — Subjective Logic Evidential Projection", ST["h2_teal"]))
    story.append(Paragraph(
        "For K = 3 directional outcomes {Down, Flat, Up}, each modality m ∈ M = {Fund, CG-DCF, Moat, News, DL-TS, Tech} "
        "outputs non-negative evidence <b>e<sub>m,t</sub> ≥ 0</b> (via Softplus head). Under Subjective Logic, Dirichlet "
        "concentration parameters are α<sub>m,k,t</sub> = e<sub>m,k,t</sub> + 1, inducing a belief mass vector <b>b<sub>m,t</sub></b> "
        "and explicit <b>epistemic uncertainty mass u<sub>m,t</sub></b> (with base rate a<sub>m,k,t</sub> = 1/K):",
        ST["body"]
    ))
    story.append(eq_block("Equation (2) — Dirichlet-Induced Evidential Opinion per Modality:", "eq1_opinion.png", width_mm=158, eq_num="(2)"))

    story.append(Paragraph("5.2  Step 2 — Modality-Specific Information-Decay Kernels", ST["h2_teal"]))
    story.append(Paragraph(
        "Because documents arrive asynchronously, let Δt<sub>m,t</sub> = t − t<sup>pub</sup><sub>m</sub> ≥ 0 be the calendar "
        "age since publication and r<sub>m,t</sub> ∈ [0, 1] be the calibrated retrieval relevance / source-tier score. "
        "With learnable positive decay rates <b>λ<sub>m</sub> &gt; 0</b> (constrained via Softplus and regularized by domain "
        "half-life priors), aging <i>shrinks belief mass directly into vacuous uncertainty mass</i>—preventing stale filings "
        "from broadcasting false conviction:",
        ST["body"]
    ))
    story.append(eq_block("Equation (3) — Relevance- &amp; Staleness-Aware Evidence Retention:", "eq2_decay.png", width_mm=158, eq_num="(3)"))
    story.append(Paragraph(
        "Note the exact conservation property: ∑<sub>k</sub> b̃<sub>m,k,t</sub> + ũ<sub>m,t</sub> = 1 holds identically for "
        "all Δt<sub>m,t</sub> ≥ 0. As Δt<sub>m,t</sub> → ∞ or r<sub>m,t</sub> → 0, the opinion smoothly converges to the "
        "<i>vacuous opinion</i> (0, 1/K) representing complete ignorance—zero forced signal.",
        ST["body"]
    ))

    story.append(scaled_img("fig2_decay_curves.png", width_mm=172, max_h_mm=66))
    story.append(Paragraph(
        "Left: Distinct exponential half-lives match financial information decay. Right: As a quarterly filing ages past 90 days, "
        "belief mass smoothly transfers into vacuous uncertainty u(t) rather than masquerading as fresh conviction.",
        ST["caption"]
    ))

    story.append(Spacer(1, 5))
    story.append(callout_box(
        "Key Theoretical Property — Zero Forced Conviction Under Missing or Stale Data",
        "Unlike Softmax gating (which forces ∑w<sub>i</sub> = 1 even when every document is outdated or irrelevant), DECAF's "
        "decay operator preserves the Subjective Logic simplex ∑b<sub>k</sub> + u = 1 identically. When a company has no recent "
        "news, missing transcripts, or weak retrieval relevance (r<sub>m,t</sub> → 0), evidence smoothly drains into vacuous "
        "uncertainty u<sub>m,t</sub> → 1 rather than triggering hallucinated signals.",
        bg=TEAL_LT, bd=TEAL, title_col="#0D7A67"
    ))

    story.append(PageBreak())
    story.append(sec_header("5.", "Core Contribution C1 — DECAF (Conflict, Gating &amp; Training)"))
    story.append(Spacer(1, 3))

    story.append(Paragraph("5.3  Step 3 — Asymmetric Conflict Discounting &amp; Regime-Isolated Gate", ST["h2_teal"]))
    story.append(Paragraph(
        "Unlike symmetric multi-view belief fusion (DBF, AISTATS 2025), financial modalities obey <b>temporal asymmetry</b>: "
        "a fresh breaking debt-covenant warning (<i>News</i>) <i>must</i> discount a 5-month-old bullish annual report, whereas "
        "a stale annual report must <i>not</i> suppress fresh risk news. DECAF introduces a learnable <b>directional conflict "
        "matrix κ<sub>m'→m</sub> ≥ 0</b> alongside a <b>regime-isolated gating network g<sub>φ</sub>(z<sup>reg</sup><sub>t</sub>)</b> "
        "whose inputs are restricted <i>exclusively</i> to macro/market regime variables (realized volatility, VIX/India VIX, "
        "drawdown, market breadth, bid-ask/turnover liquidity) — directly applying the stability finding of <i>RG-ResMoE</i> (2026):",
        ST["body"]
    ))
    story.append(eq_block("Equation (4) — Asymmetric Conflict &amp; Regime-Isolated Reliability Discount:", "eq3_conflict.png", width_mm=160, eq_num="(4)"))
    story.append(Paragraph(
        "Here <i>Conf(ω̃<sub>m</sub>, ω̃<sub>m'</sub>)</i> measures degree of directional conflict (projected probability disagreement "
        "scaled by joint certainty (1−ũ<sub>m</sub>)(1−ũ<sub>m'</sub>)). Discounted belief mass (1−α<sub>m,t</sub>)b̃<sub>m,t</sub> "
        "is reallocated to uncertainty u<sup>disc</sup><sub>m,t</sub>, and the K opinions are combined via order-invariant Dempster / "
        "cumulative belief fusion to yield <b>ω<sup>fused</sup><sub>t</sub> = (b<sup>fused</sup><sub>t</sub>, u<sup>fused</sup><sub>t</sub>)</b>.",
        ST["body"]
    ))

    story.append(Paragraph("5.4  Step 4 — End-to-End Evidence-Calibrated Training Objective", ST["h2_teal"]))
    story.append(eq_block("Equation (5) — Joint Evidential, Calibration &amp; Cost-Aware Utility Loss:", "eq4_loss.png", width_mm=160, eq_num="(5)"))
    story.append(Paragraph(
        "<b>L<sub>edl</sub></b> is the Type-II maximum likelihood (or expected MSE) evidential loss over fused Dirichlet parameters "
        "α<sub>t</sub>; the <b>KL term</b> penalizes misleading evidence on incorrect classes (shrinking wrong predictions toward "
        "Dir(1), i.e., high u<sub>t</sub>); <b>L<sub>conflict</sub></b> enforces calibration between predicted disagreement and "
        "realized residual variance; and <b>U<sub>net</sub></b> aligns fused beliefs with transaction-cost-adjusted economic utility "
        "via straight-through/soft differentiable position weights w<sup>pos</sup><sub>t</sub>.",
        ST["body"]
    ))

    story.append(Spacer(1, 2))
    story.append(scaled_img("fig3_ecaf_vs_decaf.png", width_mm=172, max_h_mm=62))
    story.append(Paragraph(
        "Conceptual contrast under high-conflict evidence: Softmax ECAF (v1.0) is forced to distribute 100% weight across conflicting "
        "signals, while DECAF (v2.0) channels conflict and staleness into an explicit abstention mass u_fused > τ_u.",
        ST["caption"]
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("5.5  DECAF Architectural Summary &amp; Prior Regularization", ST["h2"]))
    decaf_rows = [
        [Paragraph("<b>Decay Rates (λ<sub>m</sub>)</b>", ST["td_b"]), Paragraph("Softplus-parameterized positive scalars; log-normal prior centered on domain half-life.", ST["td"]), Paragraph("Prevents news from persisting months or annual reports vanishing overnight.", ST["td"])],
        [Paragraph("<b>Conflict Matrix (κ<sub>m'→m</sub>)</b>", ST["td_b"]), Paragraph("Non-negative directional 6×6 off-diagonal matrix (regularized with L1 sparsity).", ST["td"]), Paragraph("Encodes mixed-frequency asymmetry: fresh risk overrides stale conviction.", ST["td"])],
        [Paragraph("<b>Regime Gate (g<sub>φ</sub>)</b>", ST["td_b"]), Paragraph("Lightweight 2-layer MLP (d=16, dropout 0.2) reading <i>only</i> VIX, vol, drawdown, liquidity.", ST["td"]), Paragraph("Isolates regime conditioning from noisy directional heads (RG-ResMoE rule).", ST["td"])],
        [Paragraph("<b>Combination Operator</b>", ST["td_b"]), Paragraph("Order-invariant cumulative/Dempster belief fusion over discounted Dirichlet opinions.", ST["td"]), Paragraph("Guarantees output invariance to modality ordering; exact u<sup>fused</sup> ∈ [0, 1].", ST["td"])],
    ]
    story.append(styled_table(
        ["DECAF Component", "Parameterization &amp; Regularization", "Financial / Statistical Purpose"],
        decaf_rows, [38, 72, 68], header_bg=TEAL, pad_v=3.8
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 7 — STAGE 2: TRADESENSE v2, CONFORMAL PREDICTION & SIZING
    # =========================================================================
    story.append(sec_header("6.", "Stage 2 — TradeSense v2: Conformal Timing &amp; Selective Sizing"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "Stage 2 provides the fast-timescale market forecasting, distribution-free uncertainty calibration, and "
        "transaction-cost-aware execution layer. To prevent un-principled model sprawl, v2.0 compares a compact, "
        "rigorous hierarchy of tabular, recurrent, and modern patch-attention forecasters evaluated strictly out-of-sample.",
        ST["body"]
    ))

    story.append(Paragraph("6.1  Streamlined Forecasting Backbones &amp; Feature Discipline", ST["h2"]))
    ts_rows = [
        [Paragraph("<b>Strong Tabular Baseline</b>", ST["td_b"]),
         Paragraph("LightGBM / XGBoost (quantile &amp; directional heads)", ST["td"]),
         Paragraph("Mandatory bar to beat—often outperforms deep nets on daily noisy equity returns.", ST["td"])],
        [Paragraph("<b>Recurrent Baselines</b>", ST["td_b"]),
         Paragraph("LSTM and GRU with heteroscedastic (μ, σ) head", ST["td"]),
         Paragraph("Captures sequential momentum &amp; volatility clustering across lookback window L ∈ {20, 60} d.", ST["td"])],
        [Paragraph("<b>Modern Attention Backbone</b>", ST["td_b"]),
         Paragraph("PatchTST / Time-Series Transformer", ST["td"]),
         Paragraph("Retained <i>only</i> if walk-forward out-of-sample metrics beat LightGBM/LSTM net of costs.", ST["td"])],
        [Paragraph("<b>Technical Indicator Set</b>", ST["td_b"]),
         Paragraph("RSI, MACD, EMA ratios, Bollinger z-score, ATR, realized vol, volume surge, log returns", ST["td"]),
         Paragraph("Strictly normalized using rolling/expanding <i>training-window-only</i> scalers.", ST["td"])],
    ]
    story.append(styled_table(
        ["Layer", "Model / Feature Specification", "Selection &amp; Leakage Rule"],
        ts_rows, [40, 74, 62], header_bg=AMBER, pad_v=3.8
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<b>Important Separation Rule:</b> Consistent with RG-ResMoE (2026), raw macro/regime state variables (VIX/India VIX, "
        "index drawdown, market dispersion) are kept <i>out</i> of noisy directional price heads and routed exclusively into "
        "DECAF's reliability gate and the conformal risk scaler.",
        ST["body"]
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("6.2  Online Conformal Prediction Intervals (Non-Stationary Coverage)", ST["h2"]))
    story.append(Paragraph(
        "Financial return distributions violate exchangeability and undergo sudden volatility shifts. Standard Gaussian "
        "error bands systematically under-cover tail losses during drawdowns. TradeSense v2 applies <b>Adaptive Conformal "
        "Inference (ACI)</b> over rolling calibration residuals (inspired by CPPS &amp; Conformal Optimistic Prediction, 2025–2026) "
        "to construct finite-sample adaptive return bounds <b>[L<sup>conf</sup><sub>t</sub>, U<sup>conf</sup><sub>t</sub>]</b> "
        "over forecast horizon h ∈ {5, 20} days:",
        ST["body"]
    ))
    story.append(bullet("<b>Dynamic α-Update:</b> α<sub>t+1</sub> = α<sub>t</sub> + η<sub>aci</sub> · (α<sub>target</sub> − err<sub>t</sub>), where err<sub>t</sub> = <b>1</b>{r<sub>t</sub> ∉ [L<sub>t</sub>, U<sub>t</sub>]}. Intervals widen automatically during regime stress and tighten smoothly in calm regimes."))
    story.append(bullet("<b>Multi-Horizon Utility:</b> Primary horizons: <b>h = 5 trading days</b> (swing timing) and <b>h = 20 trading days</b> (monthly post-earnings/filing alignment where fundamental signals realistically materialize)."))
    story.append(bullet("<b>Stop-Loss &amp; Target Calibration:</b> Protective exit bands derive from lower conformal quantiles L<sup>conf</sup><sub>t</sub> scaled by ATR/CVaR rather than arbitrary fixed percentages (e.g., hard-coded −5%)."))

    story.append(Spacer(1, 4))
    story.append(Paragraph("6.3  Cost- &amp; Abstention-Aware Selective Portfolio Controller", ST["h2_teal"]))
    story.append(Paragraph(
        "Existing selective prediction systems (e.g., FinAbstain) abstain solely when model uncertainty exceeds a statistical "
        "threshold. In real trading, abstention must jointly account for <b>epistemic uncertainty u<sup>fused</sup><sub>t</sub></b>, "
        "<b>tail risk (CVaR<sub>0.95</sub>)</b>, and <b>round-trip transaction costs c<sub>rt</sub></b> (brokerage + exchange fees "
        "+ STT/taxes + slippage estimate):",
        ST["body"]
    ))
    story.append(eq_block("Equation (6) — Selective Abstention &amp; Uncertainty-Scaled CVaR Position Sizing:", "eq6_sizing.png", width_mm=164, eq_num="(6)"))

    ctrl_rows = [
        [Paragraph("<b>WAIT / ABSTAIN</b>", ST["td_b"]),
         Paragraph("u<sup>fused</sup><sub>t</sub> &gt; τ<sub>u</sub>  <b>OR</b>  expected edge fails to exceed round-trip cost c<sub>rt</sub> + buffer δ<sub>req</sub>.", ST["td"]),
         Paragraph("Zero new exposure (cash/hold existing); logs exact cause (<i>staleness / conflict / cost / vol</i>).", ST["td"])],
        [Paragraph("<b>BUY / SCALE-IN</b>", ST["td_b"]),
         Paragraph("b<sup>fused</sup><sub>Up</sub> − b<sup>fused</sup><sub>Down</sub> &gt; τ<sub>dir</sub>, u<sup>fused</sup><sub>t</sub> ≤ τ<sub>u</sub>, and conformal lower edge clears c<sub>rt</sub>.", ST["td"]),
         Paragraph("Continuous size w<sup>pos</sup><sub>t</sub> capped at w<sub>max</sub> and sector/portfolio risk budget.", ST["td"])],
        [Paragraph("<b>TECHNICAL EXIT</b>", ST["td_b"]),
         Paragraph("Short-horizon conformal stop breached or ω<sub>tech</sub> reverses while CG-DCF thesis remains intact.", ST["td"]),
         Paragraph("Reduces/exits tactical position <i>without</i> flagging the underlying business as impaired.", ST["td"])],
        [Paragraph("<b>THESIS-BREAK EXIT</b>", ST["td_b"]),
         Paragraph("Slow-layer CG-DCF posterior P(IV<sub>t</sub>) shifts adversely below market price or verified risk event fires.", ST["td"]),
         Paragraph("Hard override regardless of bullish technicals; generates cited provenance alert.", ST["td"])],
    ]
    story.append(styled_table(
        ["Action State", "Trigger Condition (Validated on Train/Val Only)", "Portfolio &amp; Governance Semantics"],
        ctrl_rows, [33, 74, 69], header_bg=NAVY, pad_v=4.0
    ))

    story.append(Spacer(1, 5))
    story.append(callout_box(
        "Hard Safety Layer (Non-Overridable)",
        "Following best practices in institutional risk governance, the selective controller enforces hard portfolio-level constraints "
        "<i>after</i> DECAF: maximum single-name weight, sector concentration cap, liquidity participation limit (e.g., ≤ 2% of 20-day ADV), "
        "and portfolio drawdown circuit-breaker. No fused signal—even with zero uncertainty—may override these limits.",
        bg=TEAL_LT, bd=TEAL, title_col="#0D7A67"
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 8 — CONTRIBUTION C3: LEAKAGE AUDIT & COUNTERFACTUAL FAITHFULNESS
    # =========================================================================
    story.append(sec_header("7.", "Contribution C3 — Leakage Audit &amp; Counterfactual Faithfulness"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "Recent audits (<i>Profit Mirage</i>, arXiv:2510.07920; <i>Look-Ahead-Bench</i>, arXiv:2601.13770) show that backtests "
        "using pretrained LLMs routinely lose <b>50–60% of Sharpe ratio</b> out-of-sample because models memorize historical "
        "outcomes during pre-training—even when RAG timestamps are strictly filtered. DualAlpha AI v2.0 turns rigorous "
        "leakage auditing and causal faithfulness testing into a <b>first-class research contribution</b>.",
        ST["body"]
    ))

    story.append(Paragraph("7.1  Dual-Layer Memorization &amp; Look-Ahead Bias Audit", ST["h2_teal"]))
    audit_rows = [
        [Paragraph("<b>Layer 1: Timestamp &amp;<br/>Survivorship Integrity</b>", ST["td_b"]),
         Paragraph("Point-in-time exchange filing timestamps (<i>effective_date ≤ t</i>), unadjusted/split-safe alignment, "
                   "historical index membership including delisted/merged stocks, and expanding/rolling scalers fit strictly on train folds.", ST["td"]),
         Paragraph("Zero-leakage pipeline check (automated unit tests assert no doc timestamp &gt; decision date t).", ST["td"])],
        [Paragraph("<b>Layer 2: Entity- &amp; Date-<br/>Anonymization Audit</b>", ST["td_b"]),
         Paragraph("For historical test windows inside an LLM's pre-training range, mask company names, tickers, product brands, "
                   "executive names, and calendar years with synthetic placeholders (e.g., <i>[CORP_A], [YEAR_T]</i>) inside RAG passages &amp; prompts.", ST["td"]),
         Paragraph("Reports exact <b>Memorization Gap</b>:<br/><b>ΔSharpe = Sharpe<sub>raw</sub> − Sharpe<sub>anon</sub></b><br/>and ΔF1 / ΔBrier.", ST["td_red"])],
        [Paragraph("<b>Layer 3: Prospective<br/>Post-Cutoff Holdout</b>", ST["td_b"]),
         Paragraph("Reserve a strictly unseen final evaluation window <b>after</b> the pinned open-weight LLM's documented "
                   "training cutoff (plus live paper-trading log during Months 5–6).", ST["td"]),
         Paragraph("Primary headline claim relies <i>only</i> on anonymized + post-cutoff metrics.", ST["td"])],
    ]
    story.append(styled_table(
        ["Audit Layer", "Protocol Specification", "Reported Diagnostic Metric"],
        audit_rows, [39, 89, 48], header_bg=NAVY, pad_v=4.2
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("7.2  Four Controlled Counterfactual Faithfulness Tests", ST["h2_teal"]))
    story.append(Paragraph(
        "Simply plotting learned weights does <b>not</b> prove explainability. Before claiming DECAF is evidence-grounded, "
        "we run four automated intervention tests on held-out decision instances and score whether the model reacts in the "
        "theoretically required direction:",
        ST["body"]
    ))
    cf_rows = [
        [Paragraph("<b>CF-1: Staleness<br/>Aging</b>", ST["td_b"]),
         Paragraph("Keep document text fixed; artificially shift publication age Δt by +90, +180, and +365 days.", ST["td"]),
         Paragraph("Monotonic decrease in retained belief ‖b̃<sub>m</sub>‖<sub>1</sub> and monotonic rise in ũ<sub>m</sub> &amp; u<sup>fused</sup>.", ST["td"])],
        [Paragraph("<b>CF-2: Asymmetric<br/>Contradiction</b>", ST["td_b"]),
         Paragraph("Inject a fresh synthetic high-severity risk disclosure (e.g., covenant breach / probe) alongside bullish technicals &amp; old 10-K.", ST["td"]),
         Paragraph("Discount factor α<sub>fund</sub> drops sharper than α<sub>news</sub> (asymmetry ratio &gt; 1); abstention rate rises.", ST["td"])],
        [Paragraph("<b>CF-3: Retrieval<br/>Noise Corruption</b>", ST["td_b"]),
         Paragraph("Replace top-k retrieved RAG passages with semantically irrelevant chunks from unrelated companies.", ST["td"]),
         Paragraph("Cross-encoder score r<sub>m,t</sub> collapses; CG-DCF extraction drops unverified spans; u<sup>fused</sup> spikes.", ST["td"])],
        [Paragraph("<b>CF-4: Guidance<br/>Sign-Flip</b>", ST["td_b"]),
         Paragraph("Minimally edit revenue/margin guidance phrases inside a filing (e.g., <i>'14% → 5%'</i>, <i>'expanding → compressing'</i>).", ST["td"]),
         Paragraph("CG-DCF posterior median IV<sub>t</sub> shifts in the correct sign &amp; Sobol attribution highlights the edited passage.", ST["td"])],
    ]
    story.append(styled_table(
        ["Intervention Test", "Controlled Perturbation Applied", "Expected Pass Criterion (Metric)"],
        cf_rows, [31, 74, 71], header_bg=TEAL, pad_v=4.0
    ))
    story.append(Spacer(1, 3.5))
    story.append(Paragraph(
        "<b>Composite Faithfulness Metrics:</b> We report (i) <i>Monotonicity Score</i> (Spearman rank correlation between "
        "perturbation strength and uncertainty shift), (ii) <i>Asymmetry Ratio</i> (Δα<sub>stale→fresh</sub> vs. Δα<sub>fresh→stale</sub>), "
        "and (iii) <i>Attribution Precision@k</i> (fraction of edited passages appearing in top-k Sobol variance drivers).",
        ST["body"]
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("7.3  Benchmark Design &amp; Realistic Transaction-Cost Model", ST["h2"]))
    story.append(bullet("<b>Primary Universe (Recommended):</b> <b>Indian NSE/BSE equities</b> (e.g., historical NIFTY 100/200 constituents incl. delisted/replaced names across ≥ 6–8 years of filings + recent post-cutoff window). Ind-AS annual reports, quarterly results, SEBI exchange announcements, and concall transcripts provide rich, under-researched multimodal disclosures."))
    story.append(bullet("<b>Cross-Market Sanity Subset (Optional):</b> 50–100 US S&amp;P 100 tickers via SEC EDGAR (10-K/10-Q) to allow direct apple-to-apples positioning against US-centric baselines such as MarketSenseAI 2.0 and FinAbstain."))
    story.append(bullet("<b>Transaction-Cost Model (Delivery Equities, India Reference):</b> Explicit round-trip drag c<sub>rt</sub> modeling Securities Transaction Tax (STT), brokerage, exchange/SEBI fees, stamp duty, GST on charges, and volatility-adjusted slippage (plus sensitivity sweeps at 10, 25, 50 bps one-way)."))
    story.append(bullet("<b>Validation Split Discipline:</b> Strictly chronological <b>expanding/rolling walk-forward</b> windows with an embargo gap equal to forecast horizon h (purged CV spirit) between train/validation/test folds to eliminate overlapping-label leakage."))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 9 — EXPERIMENTAL MATRIX (E0–E10) & EVALUATION METRICS
    # =========================================================================
    story.append(sec_header("8.", "Experimental Matrix (E0–E10) &amp; Evaluation Metrics"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "To isolate <i>exactly</i> which components create real out-of-sample value, all hyperparameters, abstention thresholds "
        "(τ<sub>u</sub>, τ<sub>dir</sub>), and model selections are frozen using training/validation folds only. Results are "
        "reported across multiple random seeds with <b>block-bootstrap / Diebold–Mariano / Deflated Sharpe Ratio</b> "
        "significance tests.",
        ST["body"]
    ))
    story.append(Spacer(1, 2))

    exp_rows = [
        [Paragraph("<b>E0</b>", ST["td_b"]), Paragraph("Buy-and-Hold / Index / Equal-Weight", ST["td"]), Paragraph("Mandatory passive market benchmark (no ML).", ST["td"])],
        [Paragraph("<b>E1</b>", ST["td_b"]), Paragraph("Technical indicators + rule baseline", ST["td"]), Paragraph("Conventional non-learned timing baseline.", ST["td"])],
        [Paragraph("<b>E2</b>", ST["td_b"]), Paragraph("<b>LightGBM / XGBoost</b> (technicals + ratios)", ST["td"]), Paragraph("<b>Strong tabular baseline</b> (bar deep nets must clear).", ST["td"])],
        [Paragraph("<b>E3</b>", ST["td_b"]), Paragraph("LSTM / GRU / PatchTST + technicals", ST["td"]), Paragraph("Isolates sequential/attention DL value over E2.", ST["td"])],
        [Paragraph("<b>E4</b>", ST["td_b"]), Paragraph("Best DL (or E2) + FinBERT news &amp; event risk", ST["td"]), Paragraph("Measures textual sentiment/event contribution.", ST["td"])],
        [Paragraph("<b>E5</b>", ST["td_b"]), Paragraph("E4 + static fundamentals &amp; point DCF", ST["td"]), Paragraph("Measures conventional fundamental integration.", ST["td"])],
        [Paragraph("<b>E6</b>", ST["td_b"]), Paragraph("E5 + PiT Hybrid RAG features", ST["td"]), Paragraph("Isolates value of retrieved filing disclosures.", ST["td"])],
        [Paragraph("<b>E7</b>", ST["td_b"]), Paragraph("E6 + <b>CG-DCF Distributional Valuation (C2)</b>", ST["td"]), Paragraph("Tests citation-grounded distributional DCF vs. point DCF.", ST["td"])],
        [Paragraph("<b>E8a</b>", ST["td_b"]), Paragraph("E7 + <b>Softmax ECAF (v1.0)</b>", ST["td"]), Paragraph("Direct head-to-head test against original v1.0 proposal.", ST["td"])],
        [Paragraph("<b>E8b</b>", ST["td_b"]), Paragraph("E7 + <b>MSGCA-style Gated Cross-Attention</b>", ST["td"]), Paragraph("Published 2024 SOTA multimodal conflict-fusion baseline.", ST["td"])],
        [Paragraph("<b>E9</b>", ST["td_b"]), Paragraph("E7 + <b>FinAbstain-style Threshold Abstention</b>", ST["td"]), Paragraph("Published 2026 selective-abstention baseline.", ST["td"])],
        [Paragraph("<b>E10</b>", ST["td_teal"]), Paragraph("<b>Full DualAlpha AI v2.0 (DECAF + Conformal Sizing)</b>", ST["td_teal"]), Paragraph("<b>Full proposed system (C1 + C2 + C3).</b>", ST["td_teal"])],
    ]
    story.append(styled_table(
        ["ID", "Model / Experimental Configuration", "Controlled Scientific Purpose"],
        exp_rows, [13, 86, 77], header_bg=NAVY, pad_v=3.45
    ))

    story.append(Spacer(1, 3.5))
    story.append(Paragraph("8.1  Targeted Micro-Ablations on E10 (DECAF Internals)", ST["h2"]))
    micro_rows = [
        [Paragraph("<b>E10 − Decay</b>", ST["td_b"]), Paragraph("Fixes γ<sub>m</sub>(Δt) = r<sub>m</sub> (no temporal staleness decay).", ST["td"]), Paragraph("Proves information-decay kernels matter on aging filings.", ST["td"])],
        [Paragraph("<b>E10 − AsymConf</b>", ST["td_b"]), Paragraph("Enforces symmetric conflict matrix κ<sub>m'→m</sub> = κ<sub>m→m'</sub> (DBF baseline).", ST["td"]), Paragraph("Isolates mixed-frequency financial asymmetry gain.", ST["td"])],
        [Paragraph("<b>E10 − GateIso</b>", ST["td_b"]), Paragraph("Injects regime features directly into forecasting heads as well as gate.", ST["td"]), Paragraph("Validates RG-ResMoE stability hypothesis in finance.", ST["td"])],
        [Paragraph("<b>E10 − Conformal</b>", ST["td_b"]), Paragraph("Replaces ACI bands &amp; CVaR sizing with fixed-threshold BUY/WAIT/EXIT.", ST["td"]), Paragraph("Isolates online conformal &amp; cost-aware sizing gain.", ST["td"])],
    ]
    story.append(styled_table(
        ["Ablation", "Single Modification Relative to E10", "What It Proves"],
        micro_rows, [31, 82, 63], header_bg=TEAL, pad_v=3.4
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("8.2  Comprehensive Evaluation Metric Suite", ST["h2"]))
    met_rows = [
        [Paragraph("<b>Forecasting &amp; Calibration</b>", ST["td_b"]),
         Paragraph("MAE, RMSE, IC / Rank-IC (Spearman), Macro-F1, <b>Brier Score</b>, <b>ECE</b>, <b>Risk–Coverage AURC</b>, Conformal Empirical Coverage vs. Target (1−α) &amp; Mean Interval Width.", ST["td"])],
        [Paragraph("<b>Portfolio &amp; Cost-Aware Execution</b>", ST["td_b"]),
         Paragraph("Net Annualised Return, <b>Net Sharpe Ratio</b>, <b>Deflated Sharpe Ratio</b> (multiple-testing adjusted), Sortino, Calmar, Max Drawdown, Win Rate, Profit Factor, <b>Turnover</b>, Cost Drag (bps), and Trade Coverage (% days active).", ST["td"])],
        [Paragraph("<b>RAG &amp; CG-DCF Provenance</b>", ST["td_b"]),
         Paragraph("Retrieval Recall@k / MRR, Answer Faithfulness (entailment verifier), Citation Precision/Recall, Deterministic Arithmetic Accuracy, Human-Audited Sample Validation (n ≥ 150 QAs/extractions).", ST["td"])],
        [Paragraph("<b>Leakage &amp; Faithfulness (C3)</b>", ST["td_b"]),
         Paragraph("<b>Memorization Gap (ΔSharpe, ΔF1)</b> raw vs. entity-anonymized; Post-Cutoff vs. Historical Decay; CF-1 Staleness Monotonicity; CF-2 Asymmetry Ratio; CF-3 Noise Uncertainty Jump; CF-4 Attribution Precision@k.", ST["td"])],
        [Paragraph("<b>Regime &amp; Subgroup Robustness</b>", ST["td_b"]),
         Paragraph("Stratified performance across high- vs. low-volatility regimes (VIX terciles), bull vs. drawdown phases, earnings-event windows vs. quiet days, market-cap tiers, and sector groups.", ST["td"])],
    ]
    story.append(styled_table(
        ["Evaluation Pillar", "Primary Reported Metrics"],
        met_rows, [45, 131], header_bg=STEEL, pad_v=3.8
    ))

    story.append(Spacer(1, 3.5))
    story.append(callout_box(
        "Statistical Significance &amp; Reproducibility Rule",
        "No improvement claim will be stated from a single backtest curve. All Sharpe/return differences vs. E0, E2, E8a, and E9 "
        "require stationary block-bootstrap 95% confidence intervals (to preserve return autocorrelation), paired Diebold–Mariano tests "
        "on predictive loss, and exact reporting of random-seed variance (≥ 5 seeds for neural runs).",
        bg=ROW_ALT, bd=NAVY, title_col="#0F2744"
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 10 — TECH STACK, 6-MONTH ROADMAP & DELIVERABLES
    # =========================================================================
    story.append(sec_header("9.", "Technology Stack, Focused Roadmap &amp; Deliverables"))
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "The revised 6-month plan enforces <b>research-first scope discipline</b>: low-novelty engineering tasks (Streamlit UI "
        "polish, Docker deployment) are explicitly deferred until after core theory, benchmark integrity, counterfactual tests, "
        "and paper drafts are locked.",
        ST["body"]
    ))

    story.append(Paragraph("9.1  Recommended Open, Reproducible Technology Stack", ST["h2"]))
    stack_rows = [
        [Paragraph("<b>Core &amp; Data</b>", ST["td_b"]), Paragraph("Python 3.11+, Pandas, Polars, NumPy, SciPy, DuckDB (fast PiT SQL joins with <code>ASOF JOIN</code>)", ST["td"])],
        [Paragraph("<b>Market &amp; Filings Data</b>", ST["td_b"]), Paragraph("Official exchange disclosures (NSE/BSE / SEC EDGAR), Ind-AS/10-K PDFs + licensed historical equity/delisted feed (yfinance prototyping only)", ST["td"])],
        [Paragraph("<b>Forecasting &amp; Conformal</b>", ST["td_b"]), Paragraph("PyTorch (LSTM, GRU, PatchTST), LightGBM/XGBoost, custom Adaptive Conformal Inference (ACI) module, CVXPY / SciPy (CVaR sizing)", ST["td"])],
        [Paragraph("<b>NLP &amp; PiT LLM</b>", ST["td_b"]), Paragraph("Hugging Face Transformers, FinBERT, <b>pinned open-weight LLMs</b> (Qwen / Llama / Mistral, vLLM/Ollama) for leakage-auditable backtests; optional Gemini/GPT for live demo only", ST["td"])],
        [Paragraph("<b>PiT Hybrid RAG</b>", ST["td_b"]), Paragraph("Docling / PyMuPDF / pdfplumber (table-aware parsing), Sentence-Transformers, FAISS (metadata-filtered), <code>rank_bm25</code>, Cross-Encoder reranker", ST["td"])],
        [Paragraph("<b>DECAF &amp; Evaluation</b>", ST["td_b"]), Paragraph("PyTorch custom evidential/decay layers, SALib (Sobol attribution for CG-DCF), MLflow, Hydra configs, pytest (automated PiT leakage unit tests)", ST["td"])],
    ]
    story.append(styled_table(
        ["Layer", "Selected Technologies &amp; Audit Rationale"],
        stack_rows, [38, 138], header_bg=NAVY, pad_v=3.5
    ))

    story.append(Spacer(1, 5))
    story.append(scaled_img("fig4_roadmap_gantt.png", width_mm=174, max_h_mm=76))
    story.append(Paragraph(
        "Figure 4 compresses non-essential UI work so Months 3–5 prioritize DECAF theory, conformal sizing, E0–E10 ablations, "
        "anonymized memorization checks, and counterfactual faithfulness testing.",
        ST["caption"]
    ))

    story.append(Spacer(1, 2))
    story.append(Paragraph("9.2  Concrete Research Milestones &amp; Final Deliverables", ST["h2"]))
    deliv_rows = [
        [Paragraph("<b>M1: PiT Dataset &amp; Cost Model</b>", ST["td_b"]), Paragraph("Timestamped, survivorship-safe equity dataset + automated <i>no-future-leakage</i> unit tests + Indian STT/slippage simulator.", ST["td"])],
        [Paragraph("<b>M2: CG-DCF Engine (C2)</b>", ST["td_b"]), Paragraph("Hybrid PiT RAG + schema-verified distributional DCF producing P(IV<sub>t</sub>) and Sobol passage attributions + human audit (n ≥ 150).", ST["td"])],
        [Paragraph("<b>M3: DECAF Library (C1)</b>", ST["td_b"]), Paragraph("Reusable PyTorch module: Dirichlet projection, learnable decay kernels, asymmetric conflict matrix, regime-isolated gate &amp; ACI layer.", ST["td"])],
        [Paragraph("<b>M4: Audit &amp; Benchmark Suite (C3)</b>", ST["td_b"]), Paragraph("Entity/date anonymization pipeline + CF-1 to CF-4 counterfactual intervention harness measuring ΔSharpe and monotonicity.", ST["td"])],
        [Paragraph("<b>M5: Reproducible Paper &amp; Repo</b>", ST["td_b"]), Paragraph("Complete E0–E10 tables, regime plots, negative-result log, fixed configs/seeds, open code + anonymized evaluation scripts, camera-ready draft.", ST["td"])],
    ]
    story.append(styled_table(
        ["Deliverable", "Acceptance Criterion (Ready for Peer Review)"],
        deliv_rows, [49, 127], header_bg=TEAL, pad_v=3.6
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("9.3  Target Publication Venues (Matched to Final Empirical Strength)", ST["h2"]))
    story.append(bullet("<b>Primary Targets:</b> <i>ACM International Conference on AI in Finance (ICAIF)</i>; <i>KDD Applied Data Science Track</i>; <i>ACL/EMNLP FinNLP Workshop</i> (strong fit if CG-DCF + Indian PiT benchmark shine)."))
    story.append(bullet("<b>High-Fit Alternative / Journal Path:</b> <i>NeurIPS / AAAI Workshops on Financial ML or Uncertainty/Selective Prediction</i>; <i>IEEE TKDE / Journal of Financial Data Science / Expert Systems with Applications</i> (if cross-market US + India results are included)."))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 11 — RISKS, NEGATIVE-RESULT PROTOCOL & REFERENCES
    # =========================================================================
    story.append(sec_header("10.", "Scope, Risk Register, Negative Results &amp; References"))
    story.append(Spacer(1, 2.5))

    story.append(Paragraph("10.1  Research Risks &amp; Concrete Mitigations", ST["h2"]))
    risk_rows = [
        [Paragraph("<b>LLM Memorization Bias</b>", ST["td_b"]), Paragraph("High", ST["td_red"]),
         Paragraph("Pin open-weight models; run mandatory entity/date anonymization; treat post-cutoff live holdout as headline evidence.", ST["td"])],
        [Paragraph("<b>Decay / Gate Overfitting</b>", ST["td_b"]), Paragraph("Medium", ST["td_b"]),
         Paragraph("Constrain λ<sub>m</sub> &gt; 0 with domain half-life priors; limit gate capacity (small MLP + L2/dropout); validate across rolling folds.", ST["td"])],
        [Paragraph("<b>PDF Table Parse Errors</b>", ST["td_b"]), Paragraph("Medium", ST["td_b"]),
         Paragraph("Dual-parse numeric tables (pdfplumber + Docling); run deterministic accounting-identity checks (A = L + E); drop failed spans to u<sub>m</sub>.", ST["td"])],
        [Paragraph("<b>Delisted / Filing Access</b>", ST["td_b"]), Paragraph("High", ST["td_red"]),
         Paragraph("Document exact coverage limitations upfront; restrict claims to matched universes; avoid silent survivorship bias.", ST["td"])],
        [Paragraph("<b>Cost Erosion at h = 5 d</b>", ST["td_b"]), Paragraph("High", ST["td_red"]),
         Paragraph("Evaluate both h = 5 d and h = 20 d; embed round-trip c<sub>rt</sub> directly in abstention rule (Eq. 6); report gross vs. net Sharpe.", ST["td"])],
    ]
    story.append(styled_table(
        ["Risk", "Severity", "Mitigation Strategy"],
        risk_rows, [38, 19, 119], header_bg=NAVY, pad_v=3.6
    ))

    story.append(Spacer(1, 4))
    story.append(callout_box(
        "Commitment to Negative-Result Reporting (Strength, Not Weakness)",
        "Strong finance ML papers win trust by reporting <b>both positive and negative findings</b>. If LightGBM (E2) matches "
        "PatchTST (E3), if RAG adds statistically significant alpha <i>only</i> around earnings/event windows rather than quiet days, "
        "or if transaction costs wipe out 5-day signals while preserving 20-day signals—those exact empirical boundaries become "
        "headline scientific takeaways rather than hidden failures.",
        bg=AMBER_LT, bd=AMBER, title_col="#B45309"
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("10.2  Scope Disclaimer", ST["h2"]))
    story.append(Paragraph(
        "DualAlpha AI v2.0 is strictly an <b>academic research and decision-support prototype</b>. Its outputs represent "
        "probabilistic, evidence-conditioned analytical assessments—not guaranteed predictions or personalized investment advice. "
        "Live capital deployment would require regulatory review, licensed institutional market/filing feeds, continuous drift "
        "monitoring, cybersecurity controls, and human-in-the-loop oversight.",
        ST["body"]
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("10.3  Core Literature References (Verified 2024–2026)", ST["h2_teal"]))
    refs = [
        "[1] Torres, D., Cheng, W., &amp; Huang, H. (2026). <i>FinAbstain: Uncertainty-Calibrated Multimodal RAG for Selective Financial Forecasting.</i> arXiv:2607.24875.",
        "[2] <i>Regime-Gated Residual Mixture-of-Experts (RG-ResMoE) for Financial Forecasting and Value-at-Risk Calibration.</i> (2026). arXiv:2608.12251.",
        "[3] Benhenda, M. (2026). <i>Look-Ahead-Bench: A Standardized Benchmark of Look-ahead Bias in Point-in-Time LLMs for Finance.</i> arXiv:2601.13770.",
        "[4] <i>Profit Mirage: Revisiting Information Leakage in LLM-based Financial Agents.</i> (2025). arXiv:2510.07920.",
        "[5] Vallarino, D. (2025). <i>Adaptive Market Intelligence via Mixture-of-Experts with Volatility-Aware Gating.</i> arXiv:2508.02686.",
        "[6] Fatouros, G., Metaxas, K., Soldatos, J., &amp; Karathanassis, M. (2025). <i>MarketSenseAI 2.0: Enhancing Stock Analysis through LLM Agents.</i> arXiv:2502.00415.",
        "[7] Bezirganyan, G., Sellami, S., Berti-Équille, L., &amp; Fournier, S. (2025). <i>Multimodal Learning with Uncertainty Quantification based on Discounted Belief Fusion (DBF).</i> AISTATS 2025 / arXiv:2412.18024.",
        "[8] Zong, C., Zhou, H., et al. (2024). <i>Stock Movement Prediction with Multimodal Stable Fusion via Gated Cross-Attention Mechanism (MSGCA).</i> arXiv:2406.06594.",
        "[9] <i>TempFinRAG: Multimodal Temporal Retrieval-Augmented Generation for Point-in-Time Financial Question Answering.</i> MDPI (2025–2026).",
        "[10] <i>Conformal Predictive Portfolio Selection (CPPS)</i> &amp; <i>Conformal Optimistic Prediction (COP)</i> — Distribution-free online conformal intervals for non-stationary asset returns (2025–2026).",
        "[11] Sensoy, M., Kaplan, L., &amp; Kandemir, M. (2018). <i>Evidential Deep Learning to Quantify Classification Uncertainty.</i> NeurIPS 2018. (Foundational Subjective Logic / Dirichlet formulation.)",
        "[12] Jøsang, A. (2016). <i>Subjective Logic: A Formalism for Reasoning Under Uncertainty.</i> Springer. (Opinion algebra &amp; vacuous uncertainty mass.)",
    ]
    for r in refs:
        story.append(Paragraph(r, ST["ref"]))

    story.append(Spacer(1, 9))
    summary_strip = Table([[
        Paragraph(
            "<font size='9.5' color='#FFFFFF'><b>DUALALPHA AI v2.0</b></font><br/>"
            "<font size='7.6' color='#CBD5E1'>DuraFund v2 (PiT RAG + CG-DCF)  →  DECAF (Decay &amp; Asymmetric Evidential Fusion)  →  TradeSense v2 (Online Conformal &amp; Cost-Aware Sizing)</font>",
            ParagraphStyle("ss", fontName="DV", alignment=TA_CENTER, leading=13)
        )
    ]], colWidths=[CONTENT_W])
    summary_strip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LINEABOVE", (0, 0), (-1, 0), 2.5, TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(summary_strip)

    doc.build(story)
    print("Successfully built PDF:", OUT_PDF)


if __name__ == "__main__":
    build()
