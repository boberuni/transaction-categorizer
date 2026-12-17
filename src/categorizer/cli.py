"""Command-line interface: `python -m categorizer run <csv>` and `python -m categorizer eval`."""

import argparse
import sys
from pathlib import Path

from categorizer import config
from categorizer.cache import Cache
from categorizer.categorize import categorize
from categorizer.errors import CategorizerError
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return run_command(args)
    except CategorizerError as error:
        # Expected problems get a one-line message instead of a traceback.
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 1
