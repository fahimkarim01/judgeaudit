"""Pack the result files and the example data into docs/data/data.js for the static site.

The page reads one script file (not fetch) so that it also works when opened from disk.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

PAPER_FAMILY_RATE = {  # Omar et al. (2026), pass rates over all 20 tasks
    "zero-shot": 0.373, "few-shot": 0.353, "cot": 0.353, "ensemble": 0.413, "gepa": 0.188,
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    data = {"paperFamilyRate": PAPER_FAMILY_RATE}
    rep = read_csv(RES / "replication.csv")
    data["replication"] = [
        [r["task"], r["judge"], r["family"], int(r["passed"]), float(r["p_value"]),
         float(r["agreement_human"]), float(r["agreement_mixed"]), int(r["n_items"])]
        for r in rep
    ]
    data["metrics"] = {r["task"]: r["metric"] for r in rep}
    data["agreement"] = [
        {"task": r["task"], "metric": r["metric"], "paper": float(r["paper"]), "ours": float(r["ours"])}
        for r in read_csv(RES / "agreement_check.csv")
    ]
    data["summary"] = json.loads((RES / "replication_summary.json").read_text(encoding="utf-8"))
    for name in ("simulation", "multiplicity_summary", "items_needed_summary"):
        p = RES / f"{name}.json"
        if p.exists():
            data[name] = json.loads(p.read_text(encoding="utf-8"))
    data["example"] = (ROOT / "examples" / "cebab_stars.csv").read_text(encoding="utf-8")
    out = ROOT / "docs" / "data" / "data.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("window.JA_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes; keys:", sorted(data))


if __name__ == "__main__":
    main()
