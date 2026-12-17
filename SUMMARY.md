# SUMMARY: AI transaction categorizer (minimum version)

## What was built

- **uv project** (`pyproject.toml`, `uv.lock`, Python 3.13) with the `src/categorizer/` package.
  Dependencies: anthropic, pandas. Dev: pytest, ruff.
- **`config.py`**: 12 fixed categories, model id `claude-haiku-5-5` (cheapest current
  Haiku), prices $0.10 / $0.50 per million input / output tokens, with the source
  URL and date (Anthropic pricing page, checked 2026-12-17), batch size, retry settings, paths.
- **Test set**: `scripts/make_test_set.py` (seed 2027) writes `data/test_set.csv`,
  150 synthetic rows with messy merchant strings, mixed amount formats, 6 refunds
  (negative), 12 monthly charges over 3 months, 4 duplicate charges and 19 rows tagged
  ambiguous. Extra `tags` and `notes` columns help the label review.
  **LABELS NOT YET REVIEWED BY DOMINIQUE** (stated in the README too).
- **Categorizer**: pandas loading and cleaning (`$1,234.50`, `(12.00)`, `-$5`, whitespace,
  Excel BOM, blank rows); batches of 25 with structured output (`output_config.format`,
  a JSON schema whose `category` is an enum of the list); retries with exponential
  backoff on connection errors, 429 and 5xx; missing or invalid answers re-asked;
  SQLite cache keyed by (transaction hash, model, prompt version).
  `python -m categorizer run <csv>` writes `output/categorized.csv`.
- **Eval**: `python -m categorizer eval` compares prompts v1 and v2: overall and
  per-category accuracy, top 5 confusion pairs, seconds per 100 and cost per 100
  (from API-reported token usage). Writes `reports/eval-<date>.md` and `.json`.
  Fake runs go to `output/fake-eval-<date>.*` (git-ignored) with a "NOT real results" banner.
- **Tests and README**. The README results table says
  **[NOT RUN: Dominique runs the real eval locally]**. No real numbers exist yet.
- **Git history**: 9 small commits, one or more per part.

## Test and lint results (sandbox, fresh clone)

- `uv run pytest`: **82 passed**. Fully offline: `tests/conftest.py` blocks every socket
  connection, removes `ANTHROPIC_API_KEY` and runs each test in an empty temp folder.
- `uv run ruff check .`: **All checks passed!** `uv run ruff format --check .`: clean.
- `run --fake` and `eval --fake` (with and without `--fresh`) work end to end. The fake
  report was written only to `output/` and is not included as a result.
- The real API was **never** called. One test runs the real `anthropic.Anthropic` client
  against a mock HTTP transport to check the request shape, that a 529 is retried and
  that a 401 is reported without retrying.

What the tests cover: amount parsing and bad formats, empty file, header-only file,
missing column, bad amount row numbers, BOM; cache round trip, key parts, atomic
writes, rejection of unknown categories; batching, de-duplication, cache reuse,
`--fresh`; model skipping items, model returning an invalid category (ends as
UNCATEGORIZED and is not cached), API error then success, an API error mid-run
(earlier batches stay cached, the rerun only asks about the rest, no lost or duplicated
rows), partial answers cached before a failure, auth error not retried, no key + no
cache gives a clear message, no key is fine when all answers are cached; eval maths,
confusion ordering, per-100 maths, label checks, report files; CLI exit codes and
messages, the key never printed, `python -m categorizer` entry point.

## Review rounds per part

There was no separate reviewer subagent in this environment. Each review was
a separate critical pass by me against the BUILD.md checklist, done after the
part was written, assuming the code was wrong.

| Part | Rounds | Findings fixed |
|---|---|---|
| 1 Setup | 2 | MEDIUM: `__main__.py` imported a `cli` module that didn't exist yet. Added a stub. Round 2 clean. |
| 2 Test set | 2 | MEDIUM: generator produced 149 rows, not 150. LOW: wrong comment about where duplicates appear after sorting. Round 2 clean. |
| 3 Categorizer | 2 | HIGH: `1.234,50` was silently read as 1.23 (commas now only allowed as thousands separators). MEDIUM: after a mid-batch failure, the "N of M saved" message undercounted answers already cached. MEDIUM (round 2): prompt v2 listed "games" under Shopping, which matched one test-set row. Removed before any prompt was run, and the README/prompts.py now say that v2 shares the labelling conventions. LOW: output amounts printed as `1450.0`; JSON ids `true`/`1.0` could have counted as id 1; `noqa` lambdas in tests. |
| 4 Eval | 2 | HIGH: wrong expression for the unanswered-row count. MEDIUM: following "run, then eval" leaves v2 fully cached, so its speed/cost show n/a. Fixed with `--fresh`, a printed note, and `--fresh` in the steps below. Round 2 clean. |
| 5 Tests + README | 2 | HIGH: the README had a cost estimate ("a fraction of a cent") not backed by an output file. Removed. MEDIUM: an output CSV left open in Excel (locked on Windows) would crash with a traceback. Now a one-line error. Round 2 clean. |

## Remaining lows (not fixed)

1. If `eval` fails partway through v2, v1's report isn't written (its answers are cached,
   and `eval --fresh` measures both again).
2. A second eval on the same day overwrites that day's report files.
3. `--prompts v1 v1` collapses into one entry silently.
4. Amounts with more than 2 decimals are rounded to cents without a warning.
5. The run summary's "UNCATEGORIZED" count is distinct transactions, not rows.
6. Tests build fake SDK errors with `httpx2` (the HTTP library inside the anthropic SDK).
   If the SDK changes its HTTP library, the test helpers need a one-line update.
7. The `date` column is passed through, not validated.
8. Two runs at the same time could hit "database is locked" from SQLite (traceback).
9. Prices are hard-coded in `config.py`. Re-check them before quoting costs.
10. Commits are authored as "Claude (AI assistant)". Keep that or amend the author as you prefer.

## 3 design decisions to explain in an interview

1. **The cache key is hash(description + amount) + model + prompt version, and each batch is saved in one SQLite transaction.**
   The hash covers exactly what the model sees, so a cached answer is always an answer to
   the same question. Putting the model and prompt version in the key means changing
   either never reuses stale answers. Saving each batch atomically as it arrives means a
   crash or API outage loses nothing, and a rerun only pays for what's missing. Duplicate
   charges are sent once.
2. **Structured output, but validate anyway, and never guess.**
   The API gets a JSON schema with the category list as an `enum`, and the model answers
   by id, not by position. The code still checks every answer (bad JSON, unknown id,
   unknown category, duplicates) and re-asks only for what's missing. After 4 attempts a
   row becomes `UNCATEGORIZED`, not "Other". That label counts as wrong in the eval and is
   never cached, so a silent mislabel can't make the numbers look better.
3. **The model client is passed in, so a fake one can stand in for it, and measurement stays honest.**
   `categorize()` takes any object with `messages.create(...)`. Tests and `--fake` use
   fakes, with sockets blocked in tests, so nothing paid or networked runs by accident.
   Cost comes from the token usage the API reports, priced from `config.py`. Speed and
   cost are per 100 transactions actually sent, and fully cached runs show `n/a` rather
   than a misleading $0. Fake reports are kept out of `reports/`.

## Windows PowerShell steps for Dominique

```powershell
# 1. Unzip (change the path if changes.zip is somewhere else)
Expand-Archive -Path "$env:USERPROFILE\Downloads\changes.zip" -DestinationPath "$env:USERPROFILE\projects"
Set-Location "$env:USERPROFILE\projects\txn-categorizer"
git log --oneline            # optional: see the commit history

# 2. Install uv, then the project (uv downloads Python 3.13 if it isn't installed)
py -m pip install --user uv
py -m uv sync

# 3. Run the tests and the linter (offline, no key needed)
py -m uv run pytest
py -m uv run ruff check .

# 4. Review the labels: check the "label" column; "tags" and "notes" mark the tricky rows
code data\test_set.csv       # or: notepad data\test_set.csv
#    If you edit in Excel: File > Save As > "CSV UTF-8". Don't rerun
#    scripts\make_test_set.py afterwards (it would overwrite your edits).
#    Then commit your reviewed labels:
git add data\test_set.csv
git commit -m "Review test-set labels"

# 5. Put your API key in .env (git ignores it)
Copy-Item .env.example .env
notepad .env                 # paste your key after ANTHROPIC_API_KEY= , save, close
git status                   # .env must NOT be listed

# 6. Real run and real eval (these call the paid API)
py -m uv run python -m categorizer run data\test_set.csv
py -m uv run python -m categorizer eval --fresh
Get-ChildItem reports        # eval-<date>.md and eval-<date>.json
```

`--fresh` matters in step 6: `run` caches the v2 answers, so without it the eval would
show n/a for v2's speed and cost. Finally, copy the numbers from `reports\eval-<date>.md`
into the README results table (replacing the NOT RUN cells), remove the "LABELS NOT YET
REVIEWED" notes only if you reviewed the labels, and commit the report with the README.
