"""Run the test on every judge of the public AltRA-Test release and tabulate the verdicts.

Usage: python scripts/replicate.py DATA_DIR

DATA_DIR holds the parquet files of https://huggingface.co/datasets/naghamo/altra-test
(only the small tasks are used here). Writes results/replication.csv,
results/agreement_check.csv and results/replication_summary.json.
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judgeaudit import altra_test  # noqa: E402
from judgeaudit.data import TASK_METRIC, load_altra_release  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"

# human agreement per task as printed in Table 5 of the paper
PAPER_HUMAN_AGREEMENT = {
    "epic": 0.20, "dices350": 0.20, "chaosnli": 0.28, "measuring_hate_speech": 0.53,
    "loneliness": 0.90, "cebab_stars": 0.72, "multipref": 0.28, "scruples": 0.38,
    "summeval": 0.60, "d10k_prompts": 0.37, "convabuse": 0.72, "persuasion": 0.31,
    "fer_plus": 0.51, "cifar10h": 0.88,
}


def family(method: str) -> str:
    if method == "zs300":
        return "zero-shot"
    if method == "rf5":
        return "few-shot"
    if method in ("cot", "cotmid"):
        return "cot"
    if method == "ens":
        return "ensemble"
    if method == "gepa":
        return "gepa"
    return "other"


def main(data_dir: str):
    data_dir = Path(data_dir)
    rows, agreement = [], []
    t0 = time.time()
    for name in PAPER_HUMAN_AGREEMENT:
        task = load_altra_release(data_dir / f"{name}.parquet", name)
        print(f"{name}: {len(task.judges)} judge settings", flush=True)
        r_h = []
        for key, labels in task.judges.items():
            res = altra_test(task.human, labels, levels=task.levels, metric=task.metric, B=300, seed=0)
            r_h.append(res.agreement_human)
            model, _, method = key.partition("_")
            rows.append({
                "task": name, "metric": task.metric, "judge": key, "model": model, "method": method,
                "family": family(method), "n_items": res.n_items, "n_dropped": res.n_dropped,
                "passed": int(res.passed), "p_value": round(res.p_value, 4), "q_alpha": round(res.q_alpha, 4),
                "agreement_human": round(res.agreement_human, 4), "agreement_mixed": round(res.agreement_mixed, 4),
                "margin": round(res.margin, 4),
            })
        agreement.append({
            "task": name, "metric": task.metric, "paper": PAPER_HUMAN_AGREEMENT[name],
            "ours": round(sum(r_h) / len(r_h), 3),
        })

    with open(OUT / "replication.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "agreement_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agreement[0]))
        w.writeheader()
        w.writerows(agreement)

    by_family = defaultdict(lambda: [0, 0])
    by_task = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        by_family[r["family"]][0] += r["passed"]
        by_family[r["family"]][1] += 1
        by_task[r["task"]][r["family"]][0] += r["passed"]
        by_task[r["task"]][r["family"]][1] += 1
    summary = {
        "tasks": len(agreement), "tests": len(rows), "seconds": round(time.time() - t0),
        "pass_by_family": {f: {"passed": a, "tests": b, "rate": round(a / b, 3)} for f, (a, b) in by_family.items()},
        "pass_by_task_and_family": {t: {f: {"passed": a, "tests": b} for f, (a, b) in d.items()} for t, d in by_task.items()},
        "max_abs_agreement_gap": max(abs(a["paper"] - a["ours"]) for a in agreement),
    }
    (OUT / "replication_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["pass_by_family"], indent=2))
    print("max |paper - ours| human agreement:", summary["max_abs_agreement_gap"])


if __name__ == "__main__":
    main(sys.argv[1])
