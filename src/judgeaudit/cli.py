"""Command-line interface: ``judgeaudit test | compare | plan``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .altra import altra_test
from .data import load_csv, load_jsonl
from .multiple import audit_judges
from .planning import items_needed, stability_curve


def _read(path: str, human_prefix: str):
    p = Path(path)
    if p.suffix.lower() in {".jsonl", ".ndjson"}:
        return load_jsonl(p)
    if p.suffix.lower() == ".csv":
        return load_csv(p, human_prefix)
    raise SystemExit(f"unsupported file type {p.suffix!r}; use .csv or .jsonl")


def _levels(text: str | None):
    if not text:
        return None
    parts = [s.strip() for s in text.split(",")]
    return [int(s) for s in parts] if all(s.lstrip("-").isdigit() for s in parts) else parts


def _common(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("file", help="labels file (.csv with human_* columns, or .jsonl)")
    sub.add_argument("--metric", choices=["nominal", "ordinal"], default="nominal")
    sub.add_argument("--levels", help="allowed labels in order, comma separated (required for ordinal text labels)")
    sub.add_argument("--human-prefix", default="human", help="prefix of the human label columns in a CSV")
    sub.add_argument("--c", type=float, default=0.1, help="acceptable relative increase in human disagreement")
    sub.add_argument("--alpha", type=float, default=0.05)
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--json", action="store_true", help="print machine-readable output")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="judgeaudit", description="Can an LLM judge replace a human annotator on this task?")
    ap.add_argument("--version", action="version", version=f"judgeaudit {__version__}")
    sp = ap.add_subparsers(dest="cmd", required=True)

    t = sp.add_parser("test", help="test one judge")
    _common(t)
    t.add_argument("--judge", required=True, help="column or key of the judge to test")
    t.add_argument("--B", type=int, default=300, help="bootstrap draws")

    c = sp.add_parser("compare", help="test every judge in the file, corrected for the number tested")
    _common(c)
    c.add_argument("--adjust", choices=["holm", "bh"], default="holm")
    c.add_argument("--B", type=int, default=300)
    c.add_argument("--B-refine", type=int, default=5000)

    n = sp.add_parser("plan", help="how does the verdict depend on the number of items?")
    _common(n)
    n.add_argument("--judge", required=True)
    n.add_argument("--sizes", default="50,75,100,150,200,300")
    n.add_argument("--reps", type=int, default=40)
    n.add_argument("--B", type=int, default=200)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    human, judges = _read(args.file, args.human_prefix)
    kw = dict(levels=_levels(args.levels), metric=args.metric, c=args.c, alpha=args.alpha)

    if args.cmd == "test":
        if args.judge not in judges:
            raise SystemExit(f"judge {args.judge!r} not found; available: {', '.join(judges)}")
        res = altra_test(human, judges[args.judge], B=args.B, seed=args.seed, **kw)
        if args.json:
            d = {k: v for k, v in res.__dict__.items() if k != "delta_adj_draws"}
            print(json.dumps(d, indent=2))
        else:
            print(f"judge: {args.judge}\n{res.summary()}")
        return 0 if res.passed else 1

    if args.cmd == "compare":
        out = audit_judges(human, judges, adjust=args.adjust, B=args.B, B_refine=args.B_refine, seed=args.seed, **kw)
        if args.json:
            print(json.dumps([{"judge": v.name, "passed": v.passed_raw, "p": v.result.p_value,
                               "p_adjusted": v.p_adjusted, "passed_adjusted": v.passed_adjusted,
                               "agreement_mixed": v.result.agreement_mixed} for v in out], indent=2))
        else:
            print(f"{'judge':28s}{'raw':>6s}{'p':>9s}{'p adj':>9s}{'adjusted':>10s}{'mixed':>8s}")
            for v in sorted(out, key=lambda v: v.p_adjusted):
                print(f"{v.name:28s}{'pass' if v.passed_raw else 'fail':>6s}{v.result.p_value:9.4f}"
                      f"{v.p_adjusted:9.4f}{'pass' if v.passed_adjusted else 'fail':>10s}{v.result.agreement_mixed:8.3f}")
            print(f"\nhuman agreement {out[0].result.agreement_human:.3f}; correction: {args.adjust} over {len(out)} judges")
        return 0

    if args.cmd == "plan":
        if args.judge not in judges:
            raise SystemExit(f"judge {args.judge!r} not found; available: {', '.join(judges)}")
        sizes = [int(s) for s in args.sizes.split(",")]
        full = altra_test(human, judges[args.judge], B=args.B, seed=args.seed, **kw)
        curve = stability_curve(human, judges[args.judge], sizes, reps=args.reps, seed=args.seed, B=args.B, **kw)
        need = items_needed(curve, full.passed)
        if args.json:
            print(json.dumps({"full_sample_passed": full.passed, "pass_rate_by_items": curve, "items_needed": need}, indent=2))
        else:
            print(f"full sample ({full.n_items} items): {'PASS' if full.passed else 'FAIL'}")
            for s, r in curve.items():
                print(f"  {s:4d} items: pass rate {r:.2f}")
            print(f"smallest size agreeing with the full-sample verdict (90%): {need if need else 'not reached'}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
