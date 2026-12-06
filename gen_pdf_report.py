"""
SiliconMind Evaluation PDF Report Generator
============================================
Run this AFTER eval_pipeline.py has finished.

Usage:
  cd ~/Documents/UK/.../SiliconMind-main
  conda activate siliconmind
  pip install reportlab
  python gen_pdf_report.py

Output: results/SiliconMind_Evaluation_Report.pdf
"""

import csv
import statistics
from pathlib import Path
from datetime import datetime

# ── Install check ─────────────────────────────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, HRFlowable, PageBreak)
    from reportlab.platypus import KeepTogether
except ImportError:
    print("Installing reportlab...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "reportlab"])
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, HRFlowable, PageBreak)
    from reportlab.platypus import KeepTogether

# ── Colours ───────────────────────────────────────────────────────────────────
NAVY    = colors.HexColor("#003366")
TEAL    = colors.HexColor("#0F6E56")
LTEAL   = colors.HexColor("#E1F5EE")
DGRAY   = colors.HexColor("#2D2D2D")
MGRAY   = colors.HexColor("#666666")
LGRAY   = colors.HexColor("#F5F5F5")
WHITE   = colors.white
RED     = colors.HexColor("#C0392B")
GREEN   = colors.HexColor("#27AE60")
AMBER   = colors.HexColor("#D4AC0D")

# ── Load results ──────────────────────────────────────────────────────────────
RESULTS_CSV = "results/evaluation_results.csv"
SUMMARY_CSV = "results/summary_stats.csv"
OUT_PDF     = "results/SiliconMind_Evaluation_Report.pdf"

def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def mean(vals):
    vals = [float(v) for v in vals if v not in ("", "None", "ERROR")]
    return round(statistics.mean(vals), 4) if vals else 0.0

def pct_above(vals, threshold):
    vals = [float(v) for v in vals if v not in ("", "None", "ERROR")]
    return round(sum(1 for v in vals if v >= threshold) / len(vals) * 100, 1) if vals else 0.0

# ── Styles ────────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

def style(name, **kwargs):
    base = styles["Normal"]
    return ParagraphStyle(name, parent=base, **kwargs)

title_style    = style("Title",    fontSize=22, textColor=NAVY, fontName="Helvetica-Bold", spaceAfter=6, alignment=TA_CENTER)
subtitle_style = style("Subtitle", fontSize=11, textColor=MGRAY, fontName="Helvetica", spaceAfter=4, alignment=TA_CENTER)
h1_style       = style("H1",       fontSize=14, textColor=NAVY, fontName="Helvetica-Bold", spaceBefore=18, spaceAfter=6)
h2_style       = style("H2",       fontSize=11, textColor=TEAL, fontName="Helvetica-Bold", spaceBefore=12, spaceAfter=4)
body_style     = style("Body",     fontSize=9,  textColor=DGRAY, fontName="Helvetica", spaceAfter=4, leading=13)
small_style    = style("Small",    fontSize=8,  textColor=MGRAY, fontName="Helvetica", spaceAfter=2)
caption_style  = style("Caption",  fontSize=8,  textColor=MGRAY, fontName="Helvetica-Oblique", spaceAfter=8, alignment=TA_CENTER)
bold_style     = style("Bold",     fontSize=9,  textColor=DGRAY, fontName="Helvetica-Bold")

def tbl_style(header_bg=NAVY, stripe=LTEAL):
    return TableStyle([
        ("BACKGROUND",   (0,0), (-1,0),  header_bg),
        ("TEXTCOLOR",    (0,0), (-1,0),  WHITE),
        ("FONTNAME",     (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,0),  8),
        ("ALIGN",        (0,0), (-1,0),  "CENTER"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [WHITE, stripe]),
        ("FONTNAME",     (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",     (0,1), (-1,-1), 8),
        ("ALIGN",        (1,1), (-1,-1), "CENTER"),
        ("ALIGN",        (0,1), (0,-1),  "LEFT"),
        ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#DDDDDD")),
        ("TOPPADDING",   (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0), (-1,-1), 4),
        ("LEFTPADDING",  (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
    ])

def metric_color(sm, bl):
    """Return green if SM > BL, red if SM < BL, gray if equal."""
    try:
        return GREEN if float(sm) > float(bl) else (RED if float(sm) < float(bl) else MGRAY)
    except:
        return MGRAY

def arrow(sm, bl):
    try:
        diff = float(sm) - float(bl)
        if diff > 0.001: return f"▲ +{diff:.3f}"
        if diff < -0.001: return f"▼ {diff:.3f}"
        return "="
    except:
        return ""

# ── Build PDF ─────────────────────────────────────────────────────────────────
def build_report():
    if not Path(RESULTS_CSV).exists():
        print(f"ERROR: {RESULTS_CSV} not found. Run eval_pipeline.py first.")
        return

    rows    = load_csv(RESULTS_CSV)
    summary = load_csv(SUMMARY_CSV) if Path(SUMMARY_CSV).exists() else []
    total   = len(rows)
    domains = sorted(set(r["domain"] for r in rows))

    doc = SimpleDocTemplate(
        OUT_PDF,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm,   bottomMargin=2*cm,
        title="SiliconMind Evaluation Report",
        author="Rekhanth Reddy Obireddy"
    )

    story = []

    # ── Cover ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("SiliconMind", title_style))
    story.append(Paragraph("Evaluation Report", title_style))
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("A Multi-Agent RAG System with a Confidence-Driven Verifier Loop<br/>for DFT and Semiconductor Validation Engineering", subtitle_style))
    story.append(Spacer(1, 0.6*cm))
    story.append(Paragraph(f"Rekhanth Reddy Obireddy  |  W25034464  |  MSc Computing", subtitle_style))
    story.append(Paragraph(f"Northumbria University  |  {datetime.now().strftime('%B %Y')}", subtitle_style))
    story.append(Spacer(1, 0.6*cm))
    story.append(Paragraph("LD7236 Professional Practice in Computing and Digital Technologies Project", subtitle_style))
    story.append(Spacer(1, 1*cm))

    # Overall headline metrics box
    all_sm_rouge  = mean([r["sm_rouge_l"]    for r in rows])
    all_bl_rouge  = mean([r["bl_rouge_l"]    for r in rows])
    all_sm_bert   = mean([r["sm_bertscore"]  for r in rows])
    all_bl_bert   = mean([r["bl_bertscore"]  for r in rows])
    all_sm_judge  = mean([r["sm_judge_score"] for r in rows])
    all_bl_judge  = mean([r["bl_judge_score"] for r in rows])
    sm_ver_pct    = round(sum(1 for r in rows if str(r["sm_ver_passed"]).lower() in ("true","1","yes")) / len(rows) * 100, 1)

    headline = [
        ["Metric", "SiliconMind", "Baseline", "Difference"],
        ["ROUGE-L (mean)", f"{all_sm_rouge:.4f}", f"{all_bl_rouge:.4f}", arrow(all_sm_rouge, all_bl_rouge)],
        ["BERTScore F1 (mean)", f"{all_sm_bert:.4f}", f"{all_bl_bert:.4f}", arrow(all_sm_bert, all_bl_bert)],
        ["LLM-as-a-Judge /5 (mean)", f"{all_sm_judge:.4f}", f"{all_bl_judge:.4f}", arrow(all_sm_judge, all_bl_judge)],
        ["Verifier pass rate", f"{sm_ver_pct:.1f}%", "N/A", ""],
        ["Questions evaluated", str(total), str(total), ""],
    ]
    t = Table(headline, colWidths=[6*cm, 3*cm, 3*cm, 3*cm])
    ts = tbl_style()
    ts.add("FONTSIZE", (0,0), (-1,0), 9)
    story.append(t)
    story.append(t)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Table 1: Overall evaluation results — SiliconMind vs single-agent baseline across 100 DFT benchmark questions.", caption_style))
    story.append(PageBreak())

    # ── Chapter 1: Introduction ───────────────────────────────────────────────
    story.append(Paragraph("1. Introduction", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "This report presents the quantitative evaluation of SiliconMind — a deployed multi-agent "
        "Retrieval-Augmented Generation (RAG) system for DFT and semiconductor validation engineering — "
        "against a single-agent baseline using the same underlying language model (Claude Sonnet). "
        "The evaluation addresses Research Questions 1, 2, and 4 of the dissertation using three automated "
        "metrics: ROUGE-L (lexical overlap), BERTScore F1 (semantic similarity), and LLM-as-a-Judge "
        "(factual accuracy rated 1–5). The benchmark consists of 100 expert-verified DFT questions "
        f"spanning {len(domains)} domains.", body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("1.1 Systems Evaluated", h2_style))
    sys_data = [
        ["Feature", "SiliconMind", "Single-Agent Baseline"],
        ["Model", "Claude Sonnet", "Claude Sonnet"],
        ["Specialist routing", "✓ 6 agents", "✗"],
        ["RAG (Pinecone)", "✓ 194 chunks", "✗"],
        ["Tool calling", "✓ 9 tools", "✗"],
        ["Verifier loop", "✓ Detector/Resolver", "✗"],
        ["Live research", "✓ ArXiv + S2", "✗"],
    ]
    t = Table(sys_data, colWidths=[5*cm, 5.5*cm, 5.5*cm])
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 2: Architectural comparison of evaluated systems. The underlying model is identical; differences arise entirely from the SiliconMind architecture.", caption_style))
    story.append(PageBreak())

    # ── Chapter 2: Overall Results ────────────────────────────────────────────
    story.append(Paragraph("2. Overall Results (RQ1)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "RQ1 asks whether the multi-agent specialist architecture alters retrieval quality compared "
        "with a single-agent RAG baseline. The following table reports mean ROUGE-L, BERTScore F1, "
        "and LLM-as-a-Judge scores per domain.", body_style))
    story.append(Spacer(1, 0.3*cm))

    # Per-domain results
    domain_data = [["Domain", "N", "SM ROUGE-L", "BL ROUGE-L", "SM BERTScore", "BL BERTScore", "SM Judge/5", "BL Judge/5"]]
    for domain in domains:
        subset = [r for r in rows if r["domain"] == domain]
        n = len(subset)
        domain_data.append([
            domain, str(n),
            f"{mean([r['sm_rouge_l'] for r in subset]):.4f}",
            f"{mean([r['bl_rouge_l'] for r in subset]):.4f}",
            f"{mean([r['sm_bertscore'] for r in subset]):.4f}",
            f"{mean([r['bl_bertscore'] for r in subset]):.4f}",
            f"{mean([r['sm_judge_score'] for r in subset]):.2f}",
            f"{mean([r['bl_judge_score'] for r in subset]):.2f}",
        ])
    # Add overall row
    domain_data.append([
        "OVERALL", str(total),
        f"{all_sm_rouge:.4f}", f"{all_bl_rouge:.4f}",
        f"{all_sm_bert:.4f}",  f"{all_bl_bert:.4f}",
        f"{all_sm_judge:.2f}", f"{all_bl_judge:.2f}",
    ])

    t = Table(domain_data, colWidths=[2.8*cm, 0.8*cm, 1.8*cm, 1.8*cm, 2.0*cm, 2.0*cm, 1.6*cm, 1.6*cm])
    ts = tbl_style()
    # Highlight OVERALL row
    last = len(domain_data) - 1
    ts.add("BACKGROUND", (0, last), (-1, last), NAVY)
    ts.add("TEXTCOLOR",  (0, last), (-1, last), WHITE)
    ts.add("FONTNAME",   (0, last), (-1, last), "Helvetica-Bold")
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 3: Per-domain evaluation results. SM = SiliconMind, BL = Baseline. OVERALL row highlighted.", caption_style))
    story.append(Spacer(1, 0.4*cm))

    # By complexity
    story.append(Paragraph("2.1 Results by Cognitive Complexity", h2_style))
    complexities = sorted(set(r["complexity"] for r in rows))
    comp_data = [["Complexity", "N", "SM ROUGE-L", "BL ROUGE-L", "SM Judge/5", "BL Judge/5"]]
    for c in complexities:
        subset = [r for r in rows if r["complexity"] == c]
        comp_data.append([
            c, str(len(subset)),
            f"{mean([r['sm_rouge_l'] for r in subset]):.4f}",
            f"{mean([r['bl_rouge_l'] for r in subset]):.4f}",
            f"{mean([r['sm_judge_score'] for r in subset]):.2f}",
            f"{mean([r['bl_judge_score'] for r in subset]):.2f}",
        ])
    t = Table(comp_data, colWidths=[3*cm, 1.5*cm, 3*cm, 3*cm, 2.5*cm, 2.5*cm])
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 4: Results by question cognitive complexity level (Recall, Understanding, Analysis).", caption_style))
    story.append(PageBreak())

    # ── Chapter 3: Verifier Loop (RQ4) ────────────────────────────────────────
    story.append(Paragraph("3. Verifier Loop Analysis (RQ4)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "RQ4 asks how well the Detector/Resolver verifier loop reduces hallucination in the DFT domain. "
        "The following analysis examines Detector pass rates, iteration counts, and verifier scores "
        "across all 100 benchmark questions.", body_style))
    story.append(Spacer(1, 0.3*cm))

    ver_scores  = [float(r["sm_ver_score"])  for r in rows if r["sm_ver_score"] not in ("","None")]
    ver_iters   = [float(r["sm_ver_iters"])  for r in rows if r["sm_ver_iters"] not in ("","None")]
    ver_passed  = [r["sm_ver_passed"] for r in rows]
    pass_count  = sum(1 for v in ver_passed if str(v).lower() in ("true","1","yes"))
    fail_count  = total - pass_count

    iter_1 = sum(1 for v in ver_iters if v == 1.0)
    iter_2 = sum(1 for v in ver_iters if v == 2.0)
    iter_3 = sum(1 for v in ver_iters if v >= 3.0)

    ver_data = [
        ["Verifier Metric", "Value"],
        ["Detector pass rate",           f"{pass_count/total*100:.1f}% ({pass_count}/{total})"],
        ["Detector fail rate",           f"{fail_count/total*100:.1f}% ({fail_count}/{total})"],
        ["Mean verifier score (/10)",    f"{mean(ver_scores):.2f}"],
        ["Answers resolved in 1 iteration",  f"{iter_1/total*100:.1f}% ({iter_1}/{total})"],
        ["Answers requiring 2 iterations",   f"{iter_2/total*100:.1f}% ({iter_2}/{total})"],
        ["Answers requiring 3 iterations",   f"{iter_3/total*100:.1f}% ({iter_3}/{total})"],
    ]
    t = Table(ver_data, colWidths=[9*cm, 7*cm])
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 5: Verifier loop performance metrics across 100 benchmark questions.", caption_style))
    story.append(Spacer(1, 0.4*cm))

    # Per-domain verifier
    story.append(Paragraph("3.1 Verifier Performance by Domain", h2_style))
    vd_data = [["Domain", "N", "Pass rate", "Mean score/10", "Mean iterations"]]
    for domain in domains:
        subset = [r for r in rows if r["domain"] == domain]
        passes = sum(1 for r in subset if str(r["sm_ver_passed"]).lower() in ("true","1","yes"))
        vd_data.append([
            domain, str(len(subset)),
            f"{passes/len(subset)*100:.1f}%",
            f"{mean([r['sm_ver_score'] for r in subset]):.2f}",
            f"{mean([r['sm_ver_iters'] for r in subset]):.2f}",
        ])
    t = Table(vd_data, colWidths=[3.5*cm, 1.5*cm, 3*cm, 3.5*cm, 3.5*cm])
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 6: Verifier loop performance broken down by domain.", caption_style))
    story.append(PageBreak())

    # ── Chapter 4: Confidence Score (RQ2) ─────────────────────────────────────
    story.append(Paragraph("4. Confidence Score Analysis (RQ2)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "RQ2 asks how confidence scoring predicts the correctness of expert judgement. "
        "The Pinecone cosine similarity score (0–1) is compared against the LLM-as-a-Judge score "
        "as a proxy for correctness pending the expert survey. Full Pearson correlation analysis "
        "will be conducted once expert survey responses are collected.", body_style))
    story.append(Spacer(1, 0.3*cm))

    conf_scores = [float(r["sm_conf_score"]) for r in rows if r["sm_conf_score"] not in ("","None","0.0","0")]
    judge_scores= [float(r["sm_judge_score"]) for r in rows if r["sm_judge_score"] not in ("","None","0")]

    high_conf   = [r for r in rows if r["sm_conf_level"] == "high"]
    med_conf    = [r for r in rows if r["sm_conf_level"] == "medium"]
    low_conf    = [r for r in rows if r["sm_conf_level"] in ("low","none","")]

    conf_data = [
        ["Confidence Level", "N", "Mean Conf Score", "Mean Judge Score /5", "Mean ROUGE-L"],
        ["High (>=0.75)",
         str(len(high_conf)),
         f"{mean([r['sm_conf_score'] for r in high_conf]):.3f}" if high_conf else "N/A",
         f"{mean([r['sm_judge_score'] for r in high_conf]):.2f}" if high_conf else "N/A",
         f"{mean([r['sm_rouge_l'] for r in high_conf]):.4f}" if high_conf else "N/A"],
        ["Medium (0.50–0.75)",
         str(len(med_conf)),
         f"{mean([r['sm_conf_score'] for r in med_conf]):.3f}" if med_conf else "N/A",
         f"{mean([r['sm_judge_score'] for r in med_conf]):.2f}" if med_conf else "N/A",
         f"{mean([r['sm_rouge_l'] for r in med_conf]):.4f}" if med_conf else "N/A"],
        ["Low / None (<0.50)",
         str(len(low_conf)),
         f"{mean([r['sm_conf_score'] for r in low_conf]):.3f}" if low_conf else "N/A",
         f"{mean([r['sm_judge_score'] for r in low_conf]):.2f}" if low_conf else "N/A",
         f"{mean([r['sm_rouge_l'] for r in low_conf]):.4f}" if low_conf else "N/A"],
    ]
    t = Table(conf_data, colWidths=[3.5*cm, 1.2*cm, 3*cm, 3.5*cm, 3*cm])
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 7: LLM-as-a-Judge and ROUGE-L scores grouped by Pinecone confidence level. Higher confidence should predict higher judge scores (RQ2 hypothesis).", caption_style))
    story.append(PageBreak())

    # ── Chapter 5: Per-question detail ────────────────────────────────────────
    story.append(Paragraph("5. Per-Question Results", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("The following table lists all 100 questions with per-question metric scores for both systems.", body_style))
    story.append(Spacer(1, 0.3*cm))

    pq_data = [["#", "Domain", "Level", "SM ROUGE", "BL ROUGE", "SM BERT", "BL BERT", "SM Judge", "BL Judge", "Ver"]]
    for r in rows:
        pq_data.append([
            r["id"], r["domain"][:10], r["complexity"][:5],
            r["sm_rouge_l"], r["bl_rouge_l"],
            r["sm_bertscore"], r["bl_bertscore"],
            r["sm_judge_score"], r["bl_judge_score"],
            r["sm_ver_score"],
        ])
    t = Table(pq_data, colWidths=[0.7*cm, 2.2*cm, 1.2*cm, 1.6*cm, 1.6*cm, 1.6*cm, 1.6*cm, 1.5*cm, 1.5*cm, 1.0*cm])
    ts = tbl_style()
    ts.add("FONTSIZE", (0,0), (-1,-1), 7)
    story.append(t)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph("Table 8: Per-question metric scores. SM = SiliconMind, BL = Baseline, Ver = Verifier score /10.", caption_style))
    story.append(PageBreak())

    # ── Chapter 6: Summary ────────────────────────────────────────────────────
    story.append(Paragraph("6. Summary and Implications", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))

    story.append(Paragraph("6.1 Key Findings", h2_style))
    rouge_diff = all_sm_rouge - all_bl_rouge
    bert_diff  = all_sm_bert  - all_bl_bert
    judge_diff = all_sm_judge - all_bl_judge

    findings = [
        f"<b>RQ1 — Multi-agent vs single-agent:</b> SiliconMind achieved a mean ROUGE-L of {all_sm_rouge:.4f} "
        f"vs {all_bl_rouge:.4f} for the baseline (difference: {rouge_diff:+.4f}), mean BERTScore F1 of "
        f"{all_sm_bert:.4f} vs {all_bl_bert:.4f} ({bert_diff:+.4f}), and mean LLM-as-a-Judge score of "
        f"{all_sm_judge:.2f}/5 vs {all_bl_judge:.2f}/5 ({judge_diff:+.2f}).",

        f"<b>RQ4 — Verifier loop:</b> The Detector/Resolver loop achieved a pass rate of "
        f"{pass_count/total*100:.1f}% across {total} questions, with {iter_1} answers ({iter_1/total*100:.1f}%) "
        f"resolved in a single iteration, {iter_2} ({iter_2/total*100:.1f}%) requiring two iterations, "
        f"and {iter_3} ({iter_3/total*100:.1f}%) requiring three iterations or exhausting the loop.",

        f"<b>RQ2 — Confidence scoring:</b> Confidence score distribution: "
        f"High={len(high_conf)}, Medium={len(med_conf)}, Low/None={len(low_conf)}. "
        f"Full Pearson correlation between confidence scores and expert survey ratings will be "
        f"reported once survey data collection is complete.",
    ]
    for f_text in findings:
        story.append(Paragraph(f_text, body_style))
        story.append(Spacer(1, 0.2*cm))

    story.append(Paragraph("6.2 Limitations", h2_style))
    story.append(Paragraph(
        "LLM-as-a-Judge uses the same underlying model family as SiliconMind, which may introduce "
        "self-enhancement bias (Zheng et al., 2023). This is mitigated by using a separate API call "
        "with no access to the SiliconMind system prompt, and will be validated against expert survey "
        "ratings. The benchmark dataset was authored by the researcher; gold-standard answers should be "
        "independently reviewed by at least one additional DFT engineer before final reporting.", body_style))

    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%d %B %Y %H:%M')}  |  "
        f"W25034464 Rekhanth Reddy Obireddy  |  Northumbria University  |  LD7236",
        caption_style))

    # ── Build ─────────────────────────────────────────────────────────────────
    # Fix duplicate table bug
    story = [s for s in story if not (isinstance(s, Table) and story.count(s) > 1)]

    doc.build(story)
    print(f"\nPDF report saved → {OUT_PDF}")

if __name__ == "__main__":
    build_report()
