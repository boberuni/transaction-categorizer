"""Every setting in one place, so changing the model or a price is a one-line edit."""

from pathlib import Path

# The fixed list of categories. The model may only answer with one of these
# (enforced by the JSON schema we send, and checked again when we parse).
CATEGORIES = [
    "Groceries",
    "Dining",
    "Rent",
    "Utilities",
    "Transport",
    "Subscriptions",
    "Shopping",
    "Health",
    "Income",
    "Transfers",
    "Fees",
    "Other",
]

# Cheapest current Claude Haiku model (see the models overview:
# https://platform.claude.com/docs/en/models/overview, checked 2026-12-17).
MODEL = "claude-haiku-5-5"

# USD per million tokens.
# Source: https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-17).
# Haiku 5.5 has a higher price for prompts over 100,000 tokens; our requests are a
# few thousand tokens, so only the base price applies. Re-check before quoting costs.
PRICES_PER_MILLION_TOKENS = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    # The fake client used in tests and the sandbox costs nothing.
    "fake-model": {"input": 0.0, "output": 0.0},
}

# Transactions per API request. Bigger batches cost less (the instructions are
# sent once per request) but a failed request has to redo more work.
BATCH_SIZE = 25

# Room for about 25 short JSON answers, with plenty to spare.
MAX_TOKENS = 2048

# How many times we try one batch (API errors or missing answers) before giving up.
MAX_ATTEMPTS = 4

# Seconds to wait before retry 1, 2, 3 ... (doubles each time).
FIRST_RETRY_DELAY_SECONDS = 1.0

# Picked before any real eval was run. Change it to whichever version wins the eval.
DEFAULT_PROMPT_VERSION = "v2"

# Paths are relative to the project folder (run the commands from there).
CACHE_PATH = Path(".cache") / "categorizer.sqlite"
OUTPUT_DIR = Path("output")
REPORTS_DIR = Path("reports")
TEST_SET_PATH = Path("data") / "test_set.csv"
ENV_FILE = Path(".env")
