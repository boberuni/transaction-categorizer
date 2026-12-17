"""Command-line interface: `python -m categorizer run <csv>` and `python -m categorizer eval`."""

import argparse
import sys
from pathlib import Path

from categorizer import config
from categorizer.cache import Cache
from categorizer.categorize import categorize
from categorizer.errors import CategorizerError
from categorizer.evaluate import run_eval, write_report
from categorizer.llm import FAKE_MODEL, FakeClient, cost_usd, make_real_client
from categorizer.loader import load_transactions
from categorizer.prompts import PROMPT_VERSIONS


def get_client(fake: bool):
    """(client, model id). The real client is None when there's no key; we only
    complain about that if an answer is actually missing from the cache."""
    if fake:
        return FakeClient(), FAKE_MODEL
    return make_real_client(), config.MODEL


def run_command(args: argparse.Namespace) -> int:
    df = load_transactions(args.csv)
    client, model = get_client(args.fake)
    cache = Cache(config.CACHE_PATH)
    try:
        categories, stats = categorize(df, client, model, args.prompt, cache)
    finally:
        cache.close()

    result = df.assign(category=categories)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, encoding="utf-8", float_format="%.2f")

    cost = cost_usd(model, stats.input_tokens, stats.output_tokens)
    cost_text = "unknown (no price in config.py)" if cost is None else f"${cost:.4f}"
    if args.fake:
        print("FAKE MODEL: categories are keyword guesses, not Claude. Drop --fake for real ones.")
    print(
        f"Categorized {stats.rows} rows with {model} (prompt {args.prompt}): "
        f"{stats.from_cache} distinct transaction(s) from cache, "
        f"{stats.sent_to_api} sent to the API in {stats.requests} request(s). Cost: {cost_text}."
    )
    if stats.unanswered:
        print(
            f"Warning: {stats.unanswered} transaction(s) got no valid answer and are marked "
            "UNCATEGORIZED. Rerun to try them again."
        )
    print(f"Wrote {args.out}")
    return 0


def eval_command(args: argparse.Namespace) -> int:
    client, model = get_client(args.fake)
    cache = Cache(config.CACHE_PATH)
    try:
        report = run_eval(args.csv, client, model, args.prompts, cache, read_cache=not args.fresh)
    finally:
        cache.close()

    # Fake results go to output/ (git-ignored) so they can't be mistaken for real ones.
    out_dir = args.out_dir or (config.OUTPUT_DIR if args.fake else config.REPORTS_DIR)
    md_path, json_path = write_report(report, out_dir, fake=args.fake)

    if args.fake:
        print("FAKE MODEL: this only proves the pipeline works. The numbers are NOT real results.")
    for version, m in report["versions"].items():
        seconds = m["seconds_per_100"]
        cost = m["cost_per_100_usd"]
        print(
            f"{version}: accuracy {m['accuracy']:.1%} ({m['correct']}/{m['n']}), "
            f"sec/100 {'n/a' if seconds is None else f'{seconds:.2f}'}, "
            f"cost/100 {'n/a' if cost is None else f'${cost:.5f}'}"
        )
    if any(m["seconds_per_100"] is None for m in report["versions"].values()):
        print(
            "Note: at least one prompt version was answered entirely from the cache, so its "
            "speed and cost show n/a. Run 'eval --fresh' to measure them."
        )
    print(f"Wrote {md_path} and {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="categorizer", description="Sort bank transactions into categories with Claude."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="categorize a CSV and write output/categorized.csv")
    run.add_argument("csv", type=Path, help="CSV with date, description and amount columns")
    run.add_argument(
        "--prompt", default=config.DEFAULT_PROMPT_VERSION, choices=sorted(PROMPT_VERSIONS)
    )
    run.add_argument("--out", type=Path, default=config.OUTPUT_DIR / "categorized.csv")
    run.add_argument("--fake", action="store_true", help="offline fake model: no key, no cost")

    ev = commands.add_parser("eval", help="compare prompt versions on the labelled test set")
    ev.add_argument("--csv", type=Path, default=config.TEST_SET_PATH, help="labelled CSV")
    ev.add_argument("--prompts", nargs="+", default=["v1", "v2"], choices=sorted(PROMPT_VERSIONS))
    ev.add_argument("--fake", action="store_true", help="offline fake model: no key, no cost")
    ev.add_argument(
        "--fresh", action="store_true", help="ignore cached answers, to re-measure speed and cost"
    )
    ev.add_argument("--out-dir", type=Path, default=None, help="where to write the report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return run_command(args)
        return eval_command(args)
    except CategorizerError as error:
        # Expected problems get a one-line message instead of a traceback.
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        # E.g. the output CSV is open in Excel (Windows locks it) or a folder isn't writable.
        print(f"Error: could not read or write a file: {error}", file=sys.stderr)
        return 1
