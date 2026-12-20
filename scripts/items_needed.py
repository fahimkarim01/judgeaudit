"""How many annotated items does a verdict need? Zero-shot judges, every task.

Usage: python scripts/items_needed.py DATA_DIR

For each zero-shot judge setting the stability curve is computed on random
subsamples of 50-200 items, and the smallest size whose pass rate agrees with
the full-sample verdict (at least 90%) is recorded. Writes results/items_needed.csv
and results/items_needed_summary.json (summarised separately for judges that fail and judges that pass on the full sample).
"""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judgeaudit import altra_test  # noqa: E402
from judgeaudit.data import TASK_METRIC, load_altra_release  # noqa: E402
from judgeaudit.planning import items_needed, stability_curve  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
SIZES = (50, 75, 100, 150, 200)
REPS = 30


def summarize(rows):
    """Reached = some tested size agreed with the full-sample verdict at least 90% of the time."""
    out = {"sizes": list(SIZES), "reps": REPS, "agreement": 0.9}
    for label, verdict in (("judge_fails_full_sample", 0), ("judge_passes_full_sample", 1)):
        sel = [r for r in rows if int(r["full_verdict"]) == verdict]
        got = [int(r["items_needed"]) for r in sel if str(r["items_needed"]) != ""]
        out[label] = {
            "settings": len(sel), "reached": len(got),
            "median_items_needed": statistics.median(got) if got else None,
            "reached_by_size": {str(s): sum(1 for g in got if g <= s) for s in SIZES},
        }
    return out


def main(data_dir: str):
    data_dir = Path(data_dir)
    rows, t0 = [], time.time()
    for name in TASK_METRIC:
        task = load_altra_release(data_dir / f"{name}.parquet", name)
        for key, labels in task.judges.items():
            if not key.endswith("_zs300"):
                continue
            full = altra_test(task.human, labels, levels=task.levels, metric=task.metric, B=300, seed=0)
            curve = stability_curve(task.human, labels, SIZES, reps=REPS, seed=1,
                                    levels=task.levels, metric=task.metric, B=300)
            need = items_needed(curve, full.passed)
            rows.append({"task": name, "judge": key, "full_verdict": int(full.passed), "items_needed": need if need else "",
                         **{f"pass_at_{s}": round(curve[s], 3) for s in SIZES}})
        print(f"{name} done ({time.time() - t0:.0f}s)", flush=True)

    with open(OUT / "items_needed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    summary["seconds"] = round(time.time() - t0)
    (OUT / "items_needed_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
