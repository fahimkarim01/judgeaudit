"""Loading annotation data: the public AltRA-Test release and plain CSV/JSONL files."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# label scale of each task in the AltRA-Test release (Table 5 of the paper)
TASK_METRIC = {
    "cebab_stars": "ordinal", "convabuse": "ordinal", "d10k_prompts": "ordinal",
    "dices350": "ordinal", "epic": "ordinal", "loneliness": "ordinal",
    "measuring_hate_speech": "ordinal", "multipref": "ordinal", "persuasion": "ordinal",
    "summeval": "ordinal",
    "chaosnli": "nominal", "scruples": "nominal", "fer_plus": "nominal", "cifar10h": "nominal",
}


@dataclass
class Task:
    name: str
    metric: str
    levels: list
    human: list           # per item: list of human labels
    judges: dict          # judge key -> per item label (None if unusable)


def _normaliser(levels):
    numeric = all(isinstance(x, int) for x in levels)

    def norm(x):
        if x is None:
            return None
        try:
            return int(float(x)) if numeric else str(x)
        except (TypeError, ValueError):
            return None

    return norm


def load_altra_release(path: str | Path, name: str | None = None) -> Task:
    """Read one task file of the public AltRA-Test dataset (parquet)."""
    path = Path(path)
    name = name or path.stem
    df = pd.read_parquet(path)

    spec = [s.strip() for s in df["label_spec"].iloc[0].split(",")]
    levels = [int(s) for s in spec] if all(s.lstrip("-").isdigit() for s in spec) else spec
    norm = _normaliser(levels)

    human = []
    for raw in df["human_labels"]:
        labels = json.loads(raw) if isinstance(raw, str) else raw
        values = list(labels.values()) if isinstance(labels, dict) else list(labels)
        human.append([norm(v) for v in values])

    judges: dict[str, list] = {}
    for row in df["llm"]:
        answers = json.loads(row) if isinstance(row, str) else row
        for key in answers:
            judges.setdefault(key, [])
    for row in df["llm"]:
        answers = json.loads(row) if isinstance(row, str) else row
        for key in judges:
            val = norm(answers.get(key))
            judges[key].append(val if val in levels else None)

    return Task(name, TASK_METRIC.get(name, "nominal"), levels, human, judges)


def load_jsonl(path: str | Path) -> tuple[list, dict]:
    """One JSON object per line: ``{"human": [...], "judges": {"name": label}}``."""
    human, judges = [], {}
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        for name in row["judges"]:
            judges.setdefault(name, [])
    for row in rows:
        human.append(list(row["human"]))
        for name in judges:
            judges[name].append(row["judges"].get(name))
    return human, judges


def load_csv(path: str | Path, human_prefix: str = "human") -> tuple[list, dict]:
    """Wide CSV: columns starting with ``human_prefix`` hold human labels, all others are judges."""
    df = pd.read_csv(path)
    h_cols = [c for c in df.columns if c.startswith(human_prefix)]
    j_cols = [c for c in df.columns if c not in h_cols]
    if not h_cols or not j_cols:
        raise ValueError(f"need columns starting with {human_prefix!r} for humans and at least one other column per judge")
    human = [[v for v in row if pd.notna(v)] for row in df[h_cols].itertuples(index=False, name=None)]
    judges = {c: [None if pd.isna(v) else v for v in df[c]] for c in j_cols}
    return human, judges
