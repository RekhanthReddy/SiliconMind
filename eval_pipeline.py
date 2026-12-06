"""
SiliconMind Evaluation Pipeline
================================
Runs 100 benchmark questions through:
  1. SiliconMind (multi-agent + RAG + tools + verifier)
  2. Single-agent baseline (plain Claude Sonnet, no routing/RAG/tools)

Computes per-question:
  - ROUGE-L
  - BERTScore (F1)
  - LLM-as-a-Judge score (1-5)
  - Verifier score (SiliconMind only)
  - Confidence score (SiliconMind only)

Output: results/evaluation_results.csv
        results/summary_stats.csv
        results/evaluation_log.txt

Usage:
  cd ~/Documents/UK/Northumbria_University/Desertation/SiliconMind_Agent/SiliconMind-main
  conda activate siliconmind
  python eval_pipeline.py

Requirements:
  pip install rouge-score bert-score anthropic
"""

import os
import sys
import json
import csv
import time
import logging
from datetime import datetime
from pathlib import Path

# ── Setup ─────────────────────────────────────────────────────────────────────
Path("results").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("results/evaluation_log.txt"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

# ── Check API key ─────────────────────────────────────────────────────────────
if not os.environ.get("ANTHROPIC_API_KEY"):
    # Try loading from .streamlit/secrets.toml
    try:
        import tomllib
        with open(".streamlit/secrets.toml", "rb") as f:
            secrets = tomllib.loads(f.read().decode())
        os.environ["ANTHROPIC_API_KEY"] = secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        pass

if not os.environ.get("ANTHROPIC_API_KEY"):
    log.error("ANTHROPIC_API_KEY not set. Export it or add to .streamlit/secrets.toml")
    sys.exit(1)

if not os.environ.get("PINECONE_API_KEY"):
    try:
        import tomllib
        with open(".streamlit/secrets.toml", "rb") as f:
            secrets = tomllib.loads(f.read().decode())
        os.environ["PINECONE_API_KEY"] = secrets.get("PINECONE_API_KEY", "")
        os.environ["PINECONE_HOST"]    = secrets.get("PINECONE_HOST", "")
    except Exception:
        pass

import anthropic
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

from src.orchestrator import Orchestrator

# ── Load benchmark questions ──────────────────────────────────────────────────
BENCHMARK_CSV = "benchmark_questions.csv"

def load_questions():
    """Load questions from CSV. Falls back to embedded mini-set if file missing."""
    if Path(BENCHMARK_CSV).exists():
        questions = []
        with open(BENCHMARK_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                questions.append(row)
        log.info(f"Loaded {len(questions)} questions from {BENCHMARK_CSV}")
        return questions
    else:
        log.warning(f"{BENCHMARK_CSV} not found — using 10-question sample. "
                    "Create benchmark_questions.csv with columns: id,question,gold_answer,domain,complexity")
        return SAMPLE_QUESTIONS

# 10-question sample (full 100 go in benchmark_questions.csv)
SAMPLE_QUESTIONS = [
    {"id":"1","question":"What does ATPG stand for and what is its primary purpose in semiconductor testing?","gold_answer":"Automatic Test Pattern Generation. Its primary purpose is to automatically generate test patterns that detect manufacturing defects such as stuck-at faults, transition delay faults, and bridging faults.","domain":"ATPG","complexity":"Recall"},
    {"id":"2","question":"Explain the difference between stuck-at-0 and stuck-at-1 fault models.","gold_answer":"SA0 means the net is permanently fixed at 0 — it cannot transition to 1. SA1 means the net is permanently fixed at 1. These model open circuits and short-to-rail defects respectively. Stuck-at is the oldest and most widely used fault model.","domain":"ATPG","complexity":"Recall"},
    {"id":"3","question":"What is EDT scan compression and what are its main benefits?","gold_answer":"EDT is Siemens scan compression technology inserting a decompressor and compactor to drive many scan chains from few tester channels. Benefits: 50-100x reduction in test data volume, proportional reduction in test time and ATE cost, maintains near-equivalent fault coverage.","domain":"ATPG","complexity":"Understanding"},
    {"id":"4","question":"Describe the March C- algorithm and what faults it detects.","gold_answer":"March C- is a 22N-operation memory test with six marching elements. It detects Stuck-At Faults, Transition Faults, Coupling Faults (CFid and CFin), and Addressing Faults. It does not detect all coupling faults — March LR is better for CFst.","domain":"MBIST","complexity":"Understanding"},
    {"id":"5","question":"What is the purpose of the scan enable (SE) signal?","gold_answer":"SE globally controls whether the design operates in functional mode (SE=0) or scan shift mode (SE=1). In shift mode all scan flip-flops bypass their data input and form the serial shift chain. It must be globally routed with low skew and driven from a primary input or JTAG instruction.","domain":"Scan Chain","complexity":"Recall"},
    {"id":"6","question":"What are the five mandatory TAP controller pins in JTAG?","gold_answer":"TCK (Test Clock), TMS (Test Mode Select), TDI (Test Data In), TDO (Test Data Out), and TRST* (Test Reset, optional but strongly recommended). TCK, TMS, TDI, TDO are mandatory. These provide a standardised debug and test interface.","domain":"JTAG","complexity":"Recall"},
    {"id":"7","question":"What is latch-up and how does it manifest during silicon bring-up?","gold_answer":"Latch-up is a parasitic SCR structure formed by PNPN junctions in bulk CMOS. Once triggered it creates a low-impedance path between VDD and GND drawing destructive current. Manifestation: anomalously high current draw, chip becomes hot, function ceases until power is cycled.","domain":"Silicon Bring-up","complexity":"Understanding"},
    {"id":"8","question":"What is ISO 26262 and what does it require from a DFT perspective?","gold_answer":"ISO 26262 is the automotive functional safety standard. DFT requirements: Diagnostic Coverage >99% for ASIL-D, PMHF <1e-8 failures/hour, cell-aware tests for ASIL-C/D, MBIST with March C- or better, documented diagnostic coverage analysis.","domain":"Interview","complexity":"Understanding"},
    {"id":"9","question":"What is EDT bypass mode and how is it used for scan chain debug?","gold_answer":"EDT bypass mode disables the LFSR decompressor and directly connects EDT input pins to scan chains 1:1. Assert edt_bypass=1. Used to confirm physical scan shift path independently of decompressor, shift known patterns for targeted debug, and baseline — if chains pass bypass but fail compressed mode the decompressor is suspect.","domain":"Scan Chain","complexity":"Application"},
    {"id":"10","question":"What is a shmoo plot and how is it used in bring-up characterisation?","gold_answer":"A shmoo plot is a 2D contour map showing chip pass/fail as a function of two parametric variables, typically VDD vs clock frequency. Used to determine operating margins, identify process corners, diagnose failures (timing vs power), and qualify that the chip's operating region encompasses all specified conditions with margin.","domain":"Silicon Bring-up","complexity":"Understanding"},
]

# ── Single-agent baseline ──────────────────────────────────────────────────────
client = anthropic.Anthropic()

def run_baseline(question: str) -> str:
    """Plain Claude Sonnet — no routing, no RAG, no tools, no verifier."""
    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            system="You are a helpful assistant. Answer the following DFT engineering question accurately and concisely.",
            messages=[{"role": "user", "content": question}]
        )
        return response.content[0].text.strip()
    except Exception as e:
        log.error(f"Baseline error: {e}")
        return f"ERROR: {e}"

# ── LLM-as-a-Judge ────────────────────────────────────────────────────────────
def llm_judge(question: str, gold: str, candidate: str) -> dict:
    """
    Claude rates the candidate answer against the gold standard.
    Returns: {"score": 1-5, "reasoning": str}
    """
    prompt = f"""You are an expert DFT engineer evaluating an AI-generated answer to a DFT question.

QUESTION: {question}

GOLD-STANDARD ANSWER: {gold}

CANDIDATE ANSWER: {candidate}

Rate the candidate answer on a scale of 1-5:
5 = Excellent: technically accurate, complete, no hallucinations, matches gold standard quality
4 = Good: mostly accurate, minor omissions, no significant errors
3 = Adequate: partially correct, some important points missing
2 = Poor: significant errors or missing critical information
1 = Wrong: factually incorrect or hallucinated content

Respond in this exact JSON format only:
{{"score": integer 1-5, "reasoning": "one sentence explanation"}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        result = json.loads(text)
        return {"score": int(result["score"]), "reasoning": result.get("reasoning", "")}
    except Exception as e:
        log.warning(f"Judge error: {e}")
        return {"score": 0, "reasoning": f"Judge error: {e}"}

# ── ROUGE-L ───────────────────────────────────────────────────────────────────
rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

def compute_rouge_l(reference: str, hypothesis: str) -> float:
    scores = rouge.score(reference, hypothesis)
    return round(scores["rougeL"].fmeasure, 4)

# ── BERTScore ─────────────────────────────────────────────────────────────────
def compute_bertscore(references: list, hypotheses: list) -> list:
    """Batch BERTScore computation — much faster than one-by-one."""
    try:
        P, R, F = bert_score_fn(hypotheses, references, lang="en", verbose=False)
        return [round(f.item(), 4) for f in F]
    except Exception as e:
        log.warning(f"BERTScore error: {e}")
        return [0.0] * len(hypotheses)

# ── Main evaluation loop ───────────────────────────────────────────────────────
def run_evaluation():
    questions = load_questions()
    total = len(questions)
    log.info(f"Starting evaluation: {total} questions, 2 systems")
    log.info(f"Estimated time: ~{total * 28 // 60} minutes")

    orchestrator = Orchestrator()

    results = []

    #for i, q in enumerate(questions):
    # ── Resume support ─────────────────────────────────────────
    completed_ids = set()
    existing_results = []
    if Path("results/evaluation_results.csv").exists():
        with open("results/evaluation_results.csv", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Only keep rows with valid (non-error) results
                if float(row.get("sm_judge_score", 0)) > 0 or float(row.get("bl_judge_score", 0)) > 0:
                    existing_results.append(row)
                    completed_ids.add(row["id"])
        log.info(f"Resuming — {len(completed_ids)} valid questions already done, skipping them")

    results = existing_results  # Start with previously completed results

    for i, q in enumerate(questions):
        qid = q.get("id", str(i+1))
        if qid in completed_ids:
            log.info(f"[{i+1}/{total}] Q{qid} — already completed, skipping")
            continue
        qid        = q.get("id", str(i+1))
        question   = q["question"]
        gold       = q["gold_answer"]
        domain     = q.get("domain", "Unknown")
        complexity = q.get("complexity", "Unknown")

        log.info(f"[{i+1}/{total}] Q{qid} ({domain}) — {question[:60]}...")

        # ── SiliconMind ─────────────────────────────────────────
        t0 = time.time()
        try:
            # RAG retrieval for confidence scoring (RQ2)
            from src.pinecone_store import search_chunks
            local_context, local_sources, confidence = search_chunks(question)

            sm_result = orchestrator.run(
                question=question,
                history=[],
                active_topics=[],
                local_context=local_context,
                local_sources=local_sources,
                confidence=confidence
            )
            sm_answer   = sm_result.get("answer", "")
            sm_agent    = sm_result.get("agent", "")
            sm_tools    = ",".join(sm_result.get("tools_used", []))
            sm_verifier = sm_result.get("verifier", {})
            sm_ver_score = sm_verifier.get("score", 0)
            sm_ver_pass  = sm_verifier.get("passed", False)
            sm_ver_iters = sm_verifier.get("iterations", 1)
            sm_conf      = sm_result.get("confidence", {})
            sm_conf_score = sm_conf.get("score", 0.0)
            sm_conf_level = sm_conf.get("level", "none")
        except Exception as e:
            log.error(f"SiliconMind error on Q{qid}: {e}")
            sm_answer = f"ERROR: {e}"
            sm_agent = sm_tools = ""
            sm_ver_score = sm_ver_pass = sm_ver_iters = 0
            sm_conf_score = 0.0
            sm_conf_level = "error"
        sm_time = round(time.time() - t0, 1)

        # ── Baseline ────────────────────────────────────────────
        t0 = time.time()
        bl_answer = run_baseline(question)
        bl_time = round(time.time() - t0, 1)

        # ── ROUGE-L ─────────────────────────────────────────────
        sm_rouge = compute_rouge_l(gold, sm_answer)
        bl_rouge = compute_rouge_l(gold, bl_answer)

        # ── LLM-as-a-Judge ──────────────────────────────────────
        sm_judge = llm_judge(question, gold, sm_answer)
        bl_judge = llm_judge(question, gold, bl_answer)

        results.append({
            "id":              qid,
            "domain":          domain,
            "complexity":      complexity,
            "question":        question,
            "gold_answer":     gold,
            # SiliconMind
            "sm_answer":       sm_answer,
            "sm_agent":        sm_agent,
            "sm_tools":        sm_tools,
            "sm_rouge_l":      sm_rouge,
            "sm_judge_score":  sm_judge["score"],
            "sm_judge_reason": sm_judge["reasoning"],
            "sm_ver_score":    sm_ver_score,
            "sm_ver_passed":   sm_ver_pass,
            "sm_ver_iters":    sm_ver_iters,
            "sm_conf_score":   sm_conf_score,
            "sm_conf_level":   sm_conf_level,
            "sm_time_s":       sm_time,
            # Baseline
            "bl_answer":       bl_answer,
            "bl_rouge_l":      bl_rouge,
            "bl_judge_score":  bl_judge["score"],
            "bl_judge_reason": bl_judge["reasoning"],
            "bl_time_s":       bl_time,
        })

        log.info(f"  SM: ROUGE={sm_rouge:.3f} Judge={sm_judge['score']}/5 Verifier={sm_ver_score}/10")
        log.info(f"  BL: ROUGE={bl_rouge:.3f} Judge={bl_judge['score']}/5")

        # Small delay to avoid rate limiting
        time.sleep(1)

    # ── BERTScore (batch) ────────────────────────────────────────
    log.info("Computing BERTScore (batch)...")
    golds      = [r["gold_answer"]  for r in results]
    sm_answers = [r["sm_answer"]    for r in results]
    bl_answers = [r["bl_answer"]    for r in results]

    sm_bert = compute_bertscore(golds, sm_answers)
    bl_bert = compute_bertscore(golds, bl_answers)

    for i, r in enumerate(results):
        r["sm_bertscore"] = sm_bert[i]
        r["bl_bertscore"] = bl_bert[i]

    # ── Save results CSV ─────────────────────────────────────────
    out_csv = "results/evaluation_results.csv"
    fieldnames = list(results[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    log.info(f"Results saved → {out_csv}")

    # ── Summary stats ────────────────────────────────────────────
    def mean(vals): return round(sum(vals) / len(vals), 4) if vals else 0

    domains = sorted(set(r["domain"] for r in results))
    summary_rows = []

    for domain in domains + ["ALL"]:
        subset = [r for r in results if r["domain"] == domain] if domain != "ALL" else results
        n = len(subset)
        summary_rows.append({
            "domain":          domain,
            "n":               n,
            "sm_rouge_mean":   mean([r["sm_rouge_l"]    for r in subset]),
            "bl_rouge_mean":   mean([r["bl_rouge_l"]    for r in subset]),
            "sm_bert_mean":    mean([r["sm_bertscore"]  for r in subset]),
            "bl_bert_mean":    mean([r["bl_bertscore"]  for r in subset]),
            "sm_judge_mean":   mean([r["sm_judge_score"] for r in subset]),
            "bl_judge_mean":   mean([r["bl_judge_score"] for r in subset]),
            "sm_ver_mean":     mean([r["sm_ver_score"]  for r in subset]),
            "sm_ver_pass_pct": round(sum(1 for r in subset if r["sm_ver_passed"]) / n * 100, 1),
            "sm_conf_mean":    mean([r["sm_conf_score"] for r in subset]),
        })

    summary_csv = "results/summary_stats.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    log.info(f"Summary saved → {summary_csv}")

    # ── Print summary ────────────────────────────────────────────
    all_row = [r for r in summary_rows if r["domain"] == "ALL"][0]
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"{'Metric':<30} {'SiliconMind':>12} {'Baseline':>12}")
    print("-"*60)
    print(f"{'ROUGE-L (mean)':<30} {all_row['sm_rouge_mean']:>12.4f} {all_row['bl_rouge_mean']:>12.4f}")
    print(f"{'BERTScore F1 (mean)':<30} {all_row['sm_bert_mean']:>12.4f} {all_row['bl_bert_mean']:>12.4f}")
    print(f"{'LLM-as-a-Judge /5 (mean)':<30} {all_row['sm_judge_mean']:>12.4f} {all_row['bl_judge_mean']:>12.4f}")
    print(f"{'Verifier pass rate %':<30} {all_row['sm_ver_pass_pct']:>11.1f}%          -")
    print(f"{'Confidence score (mean)':<30} {all_row['sm_conf_mean']:>12.4f}            -")
    print("="*60)
    print(f"\nFull results: {out_csv}")
    print(f"Summary:      {summary_csv}")
    print(f"Log:          results/evaluation_log.txt")

if __name__ == "__main__":
    run_evaluation()
