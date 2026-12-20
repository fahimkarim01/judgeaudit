"""How many raw passes survive a correction for testing many judge settings per task?

For each task, every judge setting of the public release is tested, then Holm
(family-wise) and Benjamini-Hochberg (false discovery rate) corrections are
applied over all settings of that task. Writes results/multiplicity.csv and
results/multiplicity_summary.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judgeaudit.data import load_altra_release  # noqa: E402
from judgeaudit.multiple import adjust_pvalues, audit_judges  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
TASKS = ["epic", "dices350", "chaosnli", "measuring_hate_speech", "loneliness", "cebab_stars", "multipref",
         "scruples", "summeval", "d10k_prompts", "convabuse", "persuasion", "fer_plus", "cifar10h"]


def main(data_dir: str):
    rows, summary = [], {}
    t0 = time.time()
    for name in TASKS:
        task = load_altra_release(Path(data_dir) / f"{name}.parquet", name)
        verdicts = audit_judges(task.human, task.judges, adjust="holm", B=300, B_refine=4000,
                                levels=task.levels, metric=task.metric)
        p = [v.result.p_value for v in verdicts]
        bh = adjust_pvalues(p, "bh")
        raw = sum(v.passed_raw for v in verdicts)
        holm = sum(v.passed_adjusted for v in verdicts)
        bh_n = int((bh < 0.05).sum())
        summary[name] = {"settings": len(verdicts), "raw_pass": raw, "holm_pass": holm, "bh_pass": bh_n}
        for v, b in zip(verdicts, bh):
            rows.append({"task": name, "judge": v.name, "raw_pass": int(v.passed_raw), "p": round(v.result.p_value, 5),
                         "p_holm": round(v.p_adjusted, 5), "p_bh": round(float(b), 5),
                         "holm_pass": int(v.passed_adjusted), "bh_pass": int(b < 0.05)})
        print(f"{name:24s} settings {len(verdicts):3d}  raw {raw:3d}  holm {holm:3d}  bh {bh_n:3d}", flush=True)

    with open(OUT / "multiplicity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = {k: sum(s[k] for s in summary.values()) for k in ("settings", "raw_pass", "holm_pass", "bh_pass")}
    (OUT / "multiplicity_summary.json").write_text(json.dumps({"by_task": summary, "total": tot,
                                                               "seconds": round(time.time() - t0)}, indent=2))
    print(tot)


if __name__ == "__main__":
    main(sys.argv[1])
