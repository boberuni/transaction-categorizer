# BUILD: AI transaction categorizer with evals (minimum version)

You have never seen this project before; everything you need is in this file. The folder is empty: build from scratch.

## Who and why
The owner is Dominique, a 2nd-year Computer Science student building resume projects for Summer 2027 internships at banks, fintech and AI teams. This is a small, finished, non-Roblox project. A bank-statement CSV goes in, an LLM sorts each transaction into a fixed category list, and an eval measures accuracy, speed and cost on a labelled test set. No MCP server, no web UI. Keep it small and finished, not big and half-done.

## Environment
- Python 3.13. Use uv (`pip install uv`, then uv for the project).
- **There is no API key in the sandbox.** Build and test everything that calls Claude with a fake model client. Never try to call the real API here. Dominique runs the real, paid eval on their own PC afterwards.
- Never write, print or commit an API key. The real code reads it only from the `ANTHROPIC_API_KEY` environment variable or a project `.env`, which goes in `.gitignore`. If it's missing, print a clear message, don't crash.
- Use `git init` and small commits inside the repo, so the history ships in changes.zip.

## Stack
pandas (used for real: loading, cleaning and the eval tables), sqlite3 for the cache, the anthropic Python SDK, pytest and ruff. CLI only. Plain code with short "why" comments: Dominique must be able to explain every line in an interview. Prefer simple over clever.

For the real runs, the code should default to the cheapest current Claude Haiku model, with the model id kept in `config.py` so it's easy to change. Read token usage from the API response to compute cost, keeping prices in `config.py` with a comment saying where they came from and when.

## Plan (build one part at a time, test as you go)
1. **Setup:** `pyproject.toml`, `src/categorizer/` package, a fixed list of 10–12 categories in `config.py` (e.g. Groceries, Dining, Rent, Utilities, Transport, Subscriptions, Shopping, Health, Income, Transfers, Fees, Other), `.gitignore` (.env, .venv, output/, cache files).
2. **Test set:** seeded `scripts/make_test_set.py` writes `data/test_set.csv` with about 150 rows (date, description, amount, label). Include messy real-looking merchant strings, refunds as negative amounts, monthly subscriptions, a few duplicate charges, and some genuinely ambiguous ones (e.g. AMZN that could be groceries or shopping). All synthetic; no real people or accounts. **Don't** claim the labels were reviewed: put a clear "LABELS NOT YET REVIEWED BY DOMINIQUE" note in the README. Dominique checks them locally before the paid eval.
3. **Categorizer:** load and clean the CSV with pandas (handle "$1,234.50", "(12.00)" and stray whitespace). Send batches with structured output restricted to the category list, retry on API errors, and cache results in SQLite keyed by (transaction hash, model, prompt version) so reruns are free. CLI: `python -m categorizer run <csv>` writes `output/categorized.csv`.
4. **Eval:** `python -m categorizer eval` reports overall and per-category accuracy, the top confusion pairs, seconds per 100 and cost per 100 transactions, comparing 2 prompt versions. **Write both prompts before running either**, and never tune a prompt to the test set and present it as a fair result. It writes `reports/eval-<date>.md` and `.json`. In the sandbox, run it only with the fake client, to prove the pipeline works; don't save fake numbers as real results.
5. **Tests + README:** pytest with the fake client (no network) for parsing, the cache, the eval maths and the CLI errors. README sections: what it does, how to run it, how the test set was made, a results table left as **[NOT RUN: Dominique runs the real eval locally]**, and known limits.

## Review loop (per part)
After each part, do a separate critical review pass against the checklist below, as if someone else wrote the code: assume it's wrong and look for findings. If you can run a separate reviewer (a subagent), use one that only sees the part, the goal and the checklist. Fix anything high or medium, then re-check. **At most 2 rounds per part**; list any remaining lows in SUMMARY.md.

### Checklist
- Does it match the goal, simply enough to explain in an interview?
- Bugs, wrong maths, swallowed errors, type problems, secrets in code or logs, tests that use the network.
- Any README number not backed by a real output file is HIGH.
- Edge cases: empty CSV, missing column, odd amount formats, the model returning a category not in the list or fewer items than it was sent, an API error mid-batch (no lost or duplicated rows; the cache stays consistent), no key and no cache → a clear message.

## Done looks like
- `uv run pytest` passes and `uv run ruff check .` is clean.
- `run` and `eval` work end to end with the fake client.
- SUMMARY.md lists: what was built, test and lint results, review rounds per part, remaining lows, 3 design decisions Dominique should be able to explain (and why), and exact Windows PowerShell steps for Dominique to: unzip, `py -m uv sync`, run the tests, review the labels, put the key in `.env`, then run `run` and `eval` for the real numbers.
