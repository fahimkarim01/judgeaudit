"""Check type-I error and power of the implementation on synthetic tasks.

Design (after Section 4 of the AltRA-Test paper): 4 label values, 6 human
annotators per item, panel size 3, 200 items, alpha 0.05, c 0.1. Human and
judge noise are crossed on {0.1, ..., 0.5}: 10 pairs where the judge is worse,
10 where it is better and 5 where it is equally good.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judgeaudit.simulate import pass_rate  # noqa: E402

NOISE = [0.1, 0.2, 0.3, 0.4, 0.5]
REPS = 100
B = 500
OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    t0 = time.time()
    rows = []
    for h in NOISE:
        for j in NOISE:
            rel = "equal" if j == h else ("better" if j < h else "worse")
            rate = pass_rate(h, j, reps=REPS, B=B, seed=int(h * 100) * 7 + int(j * 100))
            rows.append({"human_noise": h, "judge_noise": j, "relation": rel, "pass_rate": rate})
            print(f"human {h:.1f} judge {j:.1f} {rel:6s} pass {rate:.2f}", flush=True)

    summary = {}
    for rel in ("better", "equal", "worse"):
        sel = [r["pass_rate"] for r in rows if r["relation"] == rel]
        summary[rel] = {"conditions": len(sel), "mean_pass_rate": sum(sel) / len(sel), "max_pass_rate": max(sel)}

    # power as a function of the number of items, over the 'better' conditions
    sizes = {}
    for n in (100, 150, 200, 300):
        rates = [
            pass_rate(h, j, reps=60, n_items=n, B=B, seed=n + int(h * 100) + int(j * 1000))
            for h in NOISE for j in NOISE if j < h
        ]
        sizes[n] = sum(rates) / len(rates)
        print(f"better judge, N={n}: pass rate {sizes[n]:.3f}", flush=True)

    result = {"design": {"levels": 4, "annotators": 6, "k": 3, "alpha": 0.05, "c": 0.1,
                         "B": B, "reps_per_condition": REPS},
              "conditions": rows, "by_relation": summary, "better_by_items": sizes,
              "seconds": round(time.time() - t0)}
    (OUT / "simulation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"by_relation": summary, "better_by_items": sizes}, indent=2))


if __name__ == "__main__":
    main()
