"""The eval: run each prompt version on the labelled test set and compare
accuracy, per-category accuracy, the most common mistakes, speed and cost."""

import hashlib
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd

from categorizer.cache import Cache
from categorizer.categorize import categorize
from categorizer.config import CATEGORIES
from categorizer.errors import InputError
from categorizer.llm import cost_usd
from categorizer.loader import load_transactions

TOP_CONFUSIONS = 5


def accuracy_metrics(labels: pd.Series, predictions: pd.Series) -> dict:
    """Overall accuracy, accuracy per true category, and the top confusion pairs."""
    df = pd.DataFrame({"label": labels.to_numpy(), "predicted": predictions.to_numpy()})
    df["correct"] = df["label"] == df["predicted"]

    # Per category = of the rows whose true label is X, how many did we get right?
    per = df.groupby("label")["correct"].agg(n="size", correct="sum")
    per_category = {
        label: {
            "n": int(row.n),
            "correct": int(row.correct),
            "accuracy": float(row.correct / row.n),
        }
        for label, row in per.iterrows()
    }

    # Confusion pairs: (true label, predicted label) for wrong answers, most common first.
    # Sorting by the names too makes ties come out in the same order every time.
    mistakes = df[~df["correct"]].groupby(["label", "predicted"]).size().reset_index(name="count")
    mistakes = mistakes.sort_values(
        ["count", "label", "predicted"], ascending=[False, True, True]
    ).head(TOP_CONFUSIONS)
    confusions = [
        {"label": r.label, "predicted": r.predicted, "count": int(r.count)}
        for r in mistakes.itertuples()
    ]

    return {
        "n": len(df),
        "correct": int(df["correct"].sum()),
        "accuracy": float(df["correct"].mean()),
        "per_category": per_category,
        "confusions": confusions,
    }


def per_100(total: float | None, count: int) -> float | None:
    """total / count * 100, or None when there's nothing to divide by."""
    if total is None or count == 0:
        return None
    return total / count * 100


def load_labelled(csv_path: Path) -> pd.DataFrame:
    df = load_transactions(csv_path)
    if "label" not in df.columns:
        raise InputError(f"{csv_path} has no 'label' column, so it can't be used for the eval.")
    unknown = sorted(set(df["label"]) - set(CATEGORIES))
    if unknown:
        raise InputError(f"{csv_path} has labels that aren't categories: {unknown}")
    return df


def run_eval(
    csv_path: Path,
    client,
    model: str,
    versions: list[str],
    cache: Cache,
    read_cache: bool = True,
) -> dict:
    """Evaluate each prompt version and return everything as a plain dict (ready for JSON)."""
    df = load_labelled(csv_path)
    results = {}
    for version in versions:
        predictions, stats = categorize(df, client, model, version, cache, read_cache=read_cache)
        metrics = accuracy_metrics(df["label"], predictions)
        cost = cost_usd(model, stats.input_tokens, stats.output_tokens)
        # Rows marked UNCATEGORIZED (no valid answer); they already count as wrong.
        metrics["unanswered_rows"] = int((~predictions.isin(CATEGORIES)).sum())
        metrics["stats"] = asdict(stats)
        metrics["cost_usd"] = cost
        # Speed and cost are measured on the transactions actually sent to the
        # API in this run. If everything came from the cache there is nothing to measure.
        metrics["seconds_per_100"] = per_100(stats.api_seconds, stats.sent_to_api)
        metrics["cost_per_100_usd"] = per_100(cost, stats.sent_to_api)
        results[version] = metrics

    return {
        "date": date.today().isoformat(),
        "model": model,
        "test_set": str(csv_path),
        "test_set_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
        "rows": len(df),
        "read_cache": read_cache,
        "versions": results,
    }


def _fmt(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else format(value, pattern)


def to_markdown(report: dict, fake: bool) -> str:
    versions = report["versions"]
    lines = []
    if fake:
        lines += [
            "> **FAKE CLIENT: pipeline test only. These are NOT real results.**",
            "> The fake model answers with keyword rules and costs nothing.",
            "",
        ]
    lines += [
        f"# Eval report {report['date']}",
        "",
        f"- Model: `{report['model']}`",
        f"- Test set: `{report['test_set']}` ({report['rows']} rows, "
        f"sha256 `{report['test_set_sha256'][:12]}`)",
        f"- Cached answers used: {'yes' if report['read_cache'] else 'no (--fresh)'}",
        "",
        "## Summary",
        "",
        "| Prompt | Accuracy | Correct | Unanswered | Sec / 100 | Cost / 100 (USD) "
        "| Sent to API | From cache | Run cost (USD) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for version, m in versions.items():
        s = m["stats"]
        lines.append(
            f"| {version} | {m['accuracy']:.1%} | {m['correct']}/{m['n']} | "
            f"{m['unanswered_rows']} | {_fmt(m['seconds_per_100'], '.2f')} | "
            f"{_fmt(m['cost_per_100_usd'], '.5f')} | {s['sent_to_api']} | {s['from_cache']} | "
            f"{_fmt(m['cost_usd'], '.5f')} |"
        )

    lines += ["", "## Accuracy per category", ""]
    lines.append("| Category | n | " + " | ".join(versions) + " |")
    lines.append("|---|---|" + "---|" * len(versions))
    first = next(iter(versions.values()))
    for category in CATEGORIES:
        if category not in first["per_category"]:
            continue
        n = first["per_category"][category]["n"]
        cells = [f"{m['per_category'][category]['accuracy']:.0%}" for m in versions.values()]
        lines.append(f"| {category} | {n} | " + " | ".join(cells) + " |")

    lines += ["", "## Top confusions (true label -> predicted)", ""]
    for version, m in versions.items():
        lines += [f"**{version}**", ""]
        if not m["confusions"]:
            lines += ["No mistakes.", ""]
            continue
        lines += ["| True | Predicted | Count |", "|---|---|---|"]
        lines += [f"| {c['label']} | {c['predicted']} | {c['count']} |" for c in m["confusions"]]
        lines.append("")

    lines += [
        "## How to read this",
        "",
        "- Speed and cost are per 100 distinct transactions sent to the API in this run "
        "(identical description + amount pairs are only sent once). "
        '"n/a" means every answer came from the cache: rerun with `--fresh` to measure.',
        "- Seconds include retry waits. Cost uses token counts from the API responses and "
        "the prices in `config.py`.",
        "- Unanswered rows (model never gave a valid category) count as wrong.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict, out_dir: Path, fake: bool) -> tuple[Path, Path]:
    """Write <out_dir>/eval-<date>.md and .json (fake runs get a fake- prefix)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{'fake-' if fake else ''}eval-{report['date']}"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    # encoding="utf-8" explicitly: Windows would otherwise default to cp1252.
    md_path.write_text(to_markdown(report, fake), encoding="utf-8")
    json_path.write_text(json.dumps({**report, "fake": fake}, indent=2), encoding="utf-8")
    return md_path, json_path
