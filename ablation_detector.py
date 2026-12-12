"""
ablation_detector.py — Does giving the Detector the retrieved documents make it stricter?

Small ablation study for RQ4. It re-runs ONLY the Detector (not the agents) on 30 answers
that SiliconMind already produced in the November 2026 evaluation
(results/evaluation_results.csv), under two conditions:

  A  "no_docs"   — the original Detector prompt (question + answer + agent only)
  B  "with_docs" — the new Detector prompt, which also receives the top-5 chunks
                   retrieved from Pinecone and a fourth EVIDENCE criterion

Each answer is judged REPS times per condition (default 3), because the API default
temperature (1.0) makes single judgements noisy. A and B calls are interleaved.

Sample (fixed, seed 42):
  - all 7 answers the LLM judge rated poor (judge score <= 2)
  - 23 others, stratified by judge score: 8 rated 3, 8 rated 4, 7 rated 5

Usage (from the repository root, with the same keys as eval_pipeline.py):
  python ablation_detector.py              # run (resumes if interrupted)
  python ablation_detector.py --analyse    # only recompute the summary from saved calls
  python ablation_detector.py --mock       # dry run with fake Detector replies (no API cost)
  python ablation_detector.py --retry-errors  # re-run only the calls that ended in an error

Outputs:
  results/ablation_detector_calls.csv     one row per Detector call
  results/ablation_detector_summary.txt   the numbers to report
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

RESULTS = Path("results")
EVAL_CSV = RESULTS / "evaluation_results.csv"
CALLS_CSV = RESULTS / "ablation_detector_calls.csv"
SUMMARY_TXT = RESULTS / "ablation_detector_summary.txt"
FIELDS = ["id", "judge", "condition", "rep", "passed", "score", "error", "truncated",
          "conf_score", "conf_level", "critique", "issues", "time_s", "raw"]


# ── Keys: load each one independently (eval_pipeline.py skipped PINECONE_HOST
#    whenever PINECONE_API_KEY was already exported, which is the likely reason
#    Q1–Q23 ran without retrieval on 18 November) ─────────────────────────────
def load_keys():
    secrets = {}
    try:
        import tomllib
        with open(".streamlit/secrets.toml", "rb") as f:
            secrets = tomllib.loads(f.read().decode())
    except Exception:
        pass
    for k in ("ANTHROPIC_API_KEY", "PINECONE_API_KEY", "PINECONE_HOST"):
        if not os.environ.get(k) and secrets.get(k):
            os.environ[k] = secrets[k]
    missing = [k for k in ("ANTHROPIC_API_KEY", "PINECONE_API_KEY", "PINECONE_HOST")
               if not os.environ.get(k)]
    return missing


# ── Sample selection ─────────────────────────────────────────────────────────
def select_sample(rows, seed=42):
    judge = lambda r: int(float(r["sm_judge_score"]))
    poor = [r for r in rows if judge(r) <= 2]
    rng = random.Random(seed)
    picked = list(poor)
    for score, n in ((3, 8), (4, 8), (5, 7)):
        pool = sorted([r for r in rows if judge(r) == score], key=lambda r: int(r["id"]))
        picked += rng.sample(pool, n)
    return sorted(picked, key=lambda r: int(r["id"]))


# ── Saved calls (for resume) ─────────────────────────────────────────────────
def load_calls():
    if not CALLS_CSV.exists():
        return []
    with open(CALLS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def upgrade_csv():
    """Add the new columns (truncated, raw) to a calls file written by the first version."""
    if not CALLS_CSV.exists():
        return
    with open(CALLS_CSV, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if set(FIELDS) <= set(rd.fieldnames or []):
            return
        rows = list(rd)
    with open(CALLS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "0" if k == "truncated" else "") for k in FIELDS})


def append_call(row):
    new = not CALLS_CSV.exists()
    with open(CALLS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# ── Run ──────────────────────────────────────────────────────────────────────
def drop_error_rows():
    """Remove calls that ended in an error so they are re-run (keeps a backup)."""
    calls = load_calls()
    if not calls:
        return 0
    bad = [c for c in calls if c["error"] == "1"]
    if bad:
        backup = CALLS_CSV.with_name(CALLS_CSV.stem + "_with_errors_backup.csv")
        backup.write_text(CALLS_CSV.read_text(encoding="utf-8"), encoding="utf-8")
        with open(CALLS_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for c in calls:
                if c["error"] != "1":
                    w.writerow({k: c.get(k, "") for k in FIELDS})
    return len(bad)


def run(reps, mock):
    with open(EVAL_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sample = select_sample(rows)
    print(f"Sample of {len(sample)} answers: Q" + ", Q".join(r["id"] for r in sample))

    if mock:
        def detect(prompt):
            s = random.randint(4, 9)
            return {"pass": s >= 7, "score": s, "critique": "mock", "issues": [], "error": False}

        def retrieve(q):
            return "mock document text", [], {"score": 0.42, "level": "low"}
    else:
        missing = load_keys()
        if missing:
            sys.exit(f"Missing keys: {', '.join(missing)}. Export them or add them to .streamlit/secrets.toml")
        import anthropic
        from src.pinecone_store import search_chunks
        client = anthropic.Anthropic()

        # Pre-flight: stop if retrieval is not working, instead of silently scoring 0
        ctx, _, conf = search_chunks("What is a stuck-at fault model in ATPG?")
        if not ctx or float(conf.get("score", 0)) == 0.0:
            sys.exit(f"Pinecone retrieval is not working (got: {conf}). Check PINECONE_API_KEY and PINECONE_HOST.")
        print(f"Pinecone OK (test query similarity {float(conf['score']):.3f})")

        def detect(prompt):
            return run_detector(client, prompt)

        def retrieve(q):
            return search_chunks(q)

    from src.orchestrator import build_detector_prompt

    upgrade_csv()
    done = {(c["id"], c["condition"], c["rep"]) for c in load_calls()}
    total = len(sample) * reps * 2
    n = len(done)
    for r in sample:
        qid, question, answer, agent = r["id"], r["question"], r["sm_answer"], r["sm_agent"]
        context, _, conf = retrieve(question)
        for rep in range(1, reps + 1):
            for cond in ("no_docs", "with_docs"):
                if (qid, cond, str(rep)) in done:
                    continue
                prompt = build_detector_prompt(question, answer, agent,
                                               context=None if cond == "no_docs" else context)
                t0 = time.time()
                res = detect(prompt)
                n += 1
                append_call({
                    "id": qid, "judge": int(float(r["sm_judge_score"])), "condition": cond, "rep": rep,
                    "passed": int(res["pass"]), "score": res["score"], "error": int(res.get("error", False)),
                    "truncated": int(res.get("truncated", False)), "raw": res.get("raw", ""),
                    "conf_score": round(float(conf.get("score", 0)), 4), "conf_level": conf.get("level", ""),
                    "critique": res["critique"], "issues": " | ".join(map(str, res["issues"])),
                    "time_s": round(time.time() - t0, 2),
                })
                flag = "ERROR" if res.get("error") else ("pass" if res["pass"] else "FAIL")
                print(f"[{n}/{total}] Q{qid} judge={r['sm_judge_score']} {cond:9s} rep{rep}: "
                      f"score {res['score']} {flag}")
    analyse()


# ── Analysis ─────────────────────────────────────────────────────────────────
def analyse():
    calls = load_calls()
    if not calls:
        sys.exit("No saved calls yet.")
    conds = ("no_docs", "with_docs")
    ok = [c for c in calls if c["error"] == "0"]
    errors = {k: sum(1 for c in calls if c["condition"] == k and c["error"] == "1") for k in conds}

    # Per answer: mean score and majority verdict per condition
    per = {}
    for c in ok:
        d = per.setdefault(c["id"], {"judge": int(c["judge"]), "no_docs": [], "with_docs": []})
        d[c["condition"]].append((int(c["passed"]), int(c["score"])))
    ids = [i for i, d in per.items() if d["no_docs"] and d["with_docs"]]

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    def stats(cond, subset):
        calls_ = [p for i in subset for p in per[i][cond]]
        majority_fail = sum(1 for i in subset
                            if sum(1 - p for p, _ in per[i][cond]) > len(per[i][cond]) / 2)
        return {
            "calls": len(calls_),
            "pass_rate": mean([p for p, _ in calls_]),
            "mean_score": mean([s for _, s in calls_]),
            "answers_failed_majority": majority_fail,
            "answers": len(subset),
        }

    groups = {
        "All answers": ids,
        "Poor answers (judge <= 2)": [i for i in ids if per[i]["judge"] <= 2],
        "Adequate answers (judge = 3)": [i for i in ids if per[i]["judge"] == 3],
        "Good answers (judge >= 4)": [i for i in ids if per[i]["judge"] >= 4],
    }

    out = []
    out.append("Detector ablation: original prompt (no documents) vs prompt with retrieved documents")
    out.append(f"Answers analysed: {len(ids)}   Detector calls: {len(calls)}   "
               f"errors: no_docs={errors['no_docs']}, with_docs={errors['with_docs']} (excluded)")
    out.append("")
    for name, subset in groups.items():
        if not subset:
            continue
        out.append(name + f" (n = {len(subset)})")
        for cond in conds:
            s = stats(cond, subset)
            out.append(f"  {cond:9s}  pass rate {s['pass_rate']*100:5.1f}% of calls   "
                       f"mean score {s['mean_score']:.2f}   "
                       f"answers failed by majority {s['answers_failed_majority']}/{s['answers']}")
        out.append("")

    # Paired comparison and agreement with the judge
    a = [mean([s for _, s in per[i]["no_docs"]]) for i in ids]
    b = [mean([s for _, s in per[i]["with_docs"]]) for i in ids]
    j = [per[i]["judge"] for i in ids]
    try:
        from scipy.stats import wilcoxon, spearmanr
        diff = [y - x for x, y in zip(a, b)]
        if any(d != 0 for d in diff):
            w = wilcoxon(a, b)
            out.append(f"Paired Wilcoxon on mean Detector score per answer: "
                       f"no_docs {mean(a):.2f} vs with_docs {mean(b):.2f}, "
                       f"W = {w.statistic:.1f}, p = {w.pvalue:.4f}")
        for cond, xs in (("no_docs", a), ("with_docs", b)):
            rho, p = spearmanr(xs, j)
            out.append(f"Spearman, Detector score vs judge score ({cond}): rho = {rho:.3f}, p = {p:.4f}")
    except ImportError:
        out.append("(scipy not installed: Wilcoxon and Spearman skipped)")
    out.append("")

    # Per poor answer detail
    out.append("Poor answers, per question (mean score; passes out of calls):")
    for i in sorted(groups["Poor answers (judge <= 2)"], key=int):
        row = f"  Q{i}:"
        for cond in conds:
            ps = per[i][cond]
            row += f"  {cond} {mean([s for _, s in ps]):.1f} ({sum(p for p, _ in ps)}/{len(ps)} pass)"
        out.append(row)

    text = "\n".join(out)
    SUMMARY_TXT.write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\nSaved: {SUMMARY_TXT} and {CALLS_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=3, help="Detector calls per answer per condition (default 3)")
    ap.add_argument("--mock", action="store_true", help="dry run with fake Detector replies, no API calls")
    ap.add_argument("--analyse", action="store_true", help="only recompute the summary from saved calls")
    ap.add_argument("--retry-errors", action="store_true", help="re-run only the calls that ended in an error")
    args = ap.parse_args()
    if not args.analyse:
        from src.orchestrator import run_detector  # noqa: F401  (also checks the patched orchestrator is present)
    if args.analyse:
        analyse()
    else:
        if args.mock:
            CALLS_CSV = RESULTS / "ablation_detector_calls_MOCK.csv"
            SUMMARY_TXT = RESULTS / "ablation_detector_summary_MOCK.txt"
        else:
            from src.orchestrator import run_detector
        upgrade_csv()
        if args.retry_errors:
            print(f"Removed {drop_error_rows()} error rows; re-running only those calls.")
        run(args.reps, args.mock)
