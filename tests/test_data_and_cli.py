import json
from pathlib import Path

import pytest

from judgeaudit.cli import main
from judgeaudit.data import load_csv, load_jsonl

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cebab_stars.csv"


def test_load_csv_splits_human_and_judge_columns(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("human_1,human_2,human_3,j\n1,2,2,2\n3,3,3,\n", encoding="utf-8")
    human, judges = load_csv(f)
    assert human == [[1, 2, 2], [3, 3, 3]]
    assert list(judges) == ["j"]
    assert judges["j"][0] == 2 and judges["j"][1] is None


def test_load_jsonl_roundtrip(tmp_path):
    f = tmp_path / "d.jsonl"
    rows = [{"human": ["a", "b", "a"], "judges": {"m": "a"}}, {"human": ["b", "b", "a"], "judges": {"m": "b"}}]
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    human, judges = load_jsonl(f)
    assert human[1] == ["b", "b", "a"] and judges["m"] == ["a", "b"]


def test_cli_test_command_on_example(capsys):
    code = main(["test", str(EXAMPLE), "--judge", "Gemini-Flash", "--metric", "ordinal", "--levels", "1,2,3,4,5"])
    assert code == 0
    assert "pass" in capsys.readouterr().out.lower()


def test_cli_rejects_unknown_judge():
    with pytest.raises(SystemExit):
        main(["test", str(EXAMPLE), "--judge", "nope"])


def test_cli_compare_json(capsys):
    assert main(["compare", str(EXAMPLE), "--metric", "ordinal", "--B-refine", "600", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["judge"] for r in rows} == {"Gemini-Flash", "Q3-14b", "L3.2-3b", "G3-4b"}
