import json
from pathlib import Path

import pandas as pd
import pytest

from categorizer.cache import Cache
from categorizer.categorize import UNCATEGORIZED
from categorizer.errors import InputError
from categorizer.evaluate import accuracy_metrics, per_100, run_eval, to_markdown, write_report
from tests.conftest import ScriptedClient


def test_accuracy_per_category_and_confusions():
    labels = pd.Series(["Dining", "Dining", "Dining", "Rent", "Groceries", "Groceries"])
    preds = pd.Series(["Dining", "Groceries", "Groceries", "Rent", "Dining", UNCATEGORIZED])
    m = accuracy_metrics(labels, preds)
    assert m["n"] == 6 and m["correct"] == 2
    assert m["accuracy"] == pytest.approx(2 / 6)
    assert m["per_category"]["Dining"] == {"n": 3, "correct": 1, "accuracy": pytest.approx(1 / 3)}
    assert m["per_category"]["Rent"]["accuracy"] == 1.0
    assert m["per_category"]["Groceries"]["accuracy"] == 0.0
    # Most common mistake first; ties sorted by name.
    assert m["confusions"] == [
        {"label": "Dining", "predicted": "Groceries", "count": 2},
        {"label": "Groceries", "predicted": "Dining", "count": 1},
        {"label": "Groceries", "predicted": UNCATEGORIZED, "count": 1},
    ]


def test_accuracy_ignores_index_alignment():
    # Different indexes must not shuffle the comparison.
    labels = pd.Series(["Dining", "Rent"], index=[10, 11])
    preds = pd.Series(["Dining", "Rent"], index=[0, 1])
    assert accuracy_metrics(labels, preds)["accuracy"] == 1.0


def test_per_100():
    assert per_100(3.0, 150) == pytest.approx(2.0)
    assert per_100(1.0, 0) is None
    assert per_100(None, 10) is None


def labelled_csv(tmp_path: Path, rows: str) -> Path:
    path = tmp_path / "labelled.csv"
    path.write_text("date,description,amount,label\n" + rows, encoding="utf-8")
    return path


def test_run_eval_end_to_end_with_scripted_client(tmp_path):
    path = labelled_csv(
        tmp_path,
        "2026-01-01,A,1.00,Groceries\n2026-01-02,B,2.00,Dining\n2026-01-03,A,1.00,Groceries\n",
    )
    cache = Cache(":memory:")
    report = run_eval(path, ScriptedClient(), "claude-haiku-5-5", ["v1", "v2"], cache)
    v1 = report["versions"]["v1"]
    assert v1["accuracy"] == pytest.approx(2 / 3)  # the client always says Groceries
    assert v1["stats"]["sent_to_api"] == 2  # the duplicate "A" is sent once
    # ScriptedClient reports 100 input + 20 output tokens per call, one call per version.
    expected_cost = (100 * 0.10 + 20 * 0.50) / 1e6
    assert v1["cost_usd"] == pytest.approx(expected_cost)
    assert v1["cost_per_100_usd"] == pytest.approx(expected_cost / 2 * 100)

    # A second eval reads the cache: same accuracy, no calls, so speed and cost are n/a.
    again = run_eval(path, ScriptedClient(), "claude-haiku-5-5", ["v1"], cache)
    assert again["versions"]["v1"]["accuracy"] == v1["accuracy"]
    assert again["versions"]["v1"]["cost_per_100_usd"] is None
    assert "n/a" in to_markdown(again, fake=False)


def test_eval_needs_label_column(tmp_path):
    path = tmp_path / "nolabel.csv"
    path.write_text("date,description,amount\n2026-01-01,A,1.00\n", encoding="utf-8")
    with pytest.raises(InputError, match="label"):
        run_eval(path, ScriptedClient(), "m", ["v1"], Cache(":memory:"))


def test_eval_rejects_unknown_labels(tmp_path):
    path = labelled_csv(tmp_path, "2026-01-01,A,1.00,Crypto\n")
    with pytest.raises(InputError, match="Crypto"):
        run_eval(path, ScriptedClient(), "m", ["v1"], Cache(":memory:"))


def test_write_report_files_and_fake_banner(tmp_path):
    path = labelled_csv(tmp_path, "2026-01-01,A,1.00,Groceries\n")
    report = run_eval(path, ScriptedClient(), "fake-model", ["v1", "v2"], Cache(":memory:"))
    md_path, json_path = write_report(report, tmp_path / "out", fake=True)
    assert md_path.name.startswith("fake-eval-") and md_path.suffix == ".md"
    assert "NOT real results" in md_path.read_text(encoding="utf-8")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["fake"] is True and set(data["versions"]) == {"v1", "v2"}

    real_md, _ = write_report(report, tmp_path / "real", fake=False)
    assert real_md.name == f"eval-{report['date']}.md"
    assert "FAKE" not in real_md.read_text(encoding="utf-8")
