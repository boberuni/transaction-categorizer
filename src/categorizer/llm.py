"""Everything about talking to Claude: the client, the answer schema, retries, cost.

Also holds FakeClient, an offline stand-in used by the tests and by --fake runs.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import anthropic

from categorizer import config

FAKE_MODEL = "fake-model"


def read_api_key(env_file: Path = config.ENV_FILE) -> str | None:
    """Return the key from the ANTHROPIC_API_KEY environment variable or a .env file.

    Returns None if there is no key. Never prints or logs the key.
    """
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, has_equals, value = line.partition("=")
            name = name.strip().removeprefix("export ").strip()
            if has_equals and name == "ANTHROPIC_API_KEY":
                value = value.strip().strip('"').strip("'")
                return value or None
    return None


def make_real_client() -> anthropic.Anthropic | None:
    """The real Anthropic client, or None when there is no API key."""
    key = read_api_key()
    if key is None:
        return None
    # max_retries=0 turns off the SDK's hidden retries: we retry ourselves in
    # categorize.py so the behaviour is visible and covered by tests.
    return anthropic.Anthropic(api_key=key, max_retries=0, timeout=60.0)


def answer_schema() -> dict:
    """JSON schema for structured output: a list of {id, category} where the
    category must be one of our fixed list (the "enum")."""
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "category": {"type": "string", "enum": config.CATEGORIES},
                    },
                    "required": ["id", "category"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    }


def response_text(response) -> str:
    """Join the text blocks of a Messages API response."""
    return "".join(block.text for block in response.content if block.type == "text")


def parse_answers(text: str, expected_ids: set[int]) -> dict[int, str]:
    """Read the model's JSON answer into {id: category}.

    Structured output should make this always valid, but we still check, and we
    silently drop anything we can't trust: bad JSON, unknown ids, categories not
    in the list, or a second answer for the same id. The caller re-asks for any
    id that's missing, so dropping is safe.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return {}
    answers: dict[int, str] = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        item_id = item.get("id")
        category = item.get("category")
        # type() is int, not isinstance: JSON true/1.0 must not count as id 1.
        if type(item_id) is not int or item_id not in expected_ids or item_id in answers:
            continue
        if category in config.CATEGORIES:
            answers[item_id] = category
    return answers


def is_retryable(error: Exception) -> bool:
    """Worth trying again: network problems, rate limits (429) and server errors (5xx).
    Not worth it: a bad key (401) or a bad request (400) will fail the same way again."""
    if isinstance(error, anthropic.APIConnectionError):  # includes timeouts
        return True
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code == 429 or error.status_code >= 500
    return False


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Dollar cost from token counts. None if we don't know the model's price."""
    prices = config.PRICES_PER_MILLION_TOKENS.get(model)
    if prices is None:
        return None
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000


# ---------------------------------------------------------------- fake client

# Simple keyword rules for the fake model. They exist only so offline runs
# produce plausible output; the fake's "accuracy" means nothing.
FAKE_RULES = [
    ("REFUND", None),  # handled below: refunds keep the merchant's category
    ("PAYROLL", "Income"),
    ("DIR DEP", "Income"),
    ("RENT", "Rent"),
    ("FEE", "Fees"),
    ("NETFLIX", "Subscriptions"),
    ("SPOTIFY", "Subscriptions"),
    ("PRIME", "Subscriptions"),
    ("ZELLE", "Transfers"),
    ("VENMO", "Transfers"),
    ("TRANSFER", "Transfers"),
    ("UBER *TRIP", "Transport"),
    ("LYFT", "Transport"),
    ("SHELL", "Transport"),
    ("EATS", "Dining"),
    ("DOORDASH", "Dining"),
    ("STARBUCKS", "Dining"),
    ("WHOLEFDS", "Groceries"),
    ("TRADER JOE", "Groceries"),
    ("KROGER", "Groceries"),
    ("AMZN", "Shopping"),
    ("AMAZON", "Shopping"),
    ("TARGET", "Shopping"),
    ("CVS", "Health"),
    ("WALGREENS", "Health"),
    ("COMCAST", "Utilities"),
    ("ENERGY", "Utilities"),
]


def fake_category(description: str) -> str:
    text = description.upper().replace(" REFUND", "").replace(" RETURN", "")
    for keyword, category in FAKE_RULES:
        if category is not None and keyword in text:
            return category
    return "Other"


class _FakeMessages:
    def create(self, *, model, max_tokens, system, messages, output_config, **kwargs):
        user_text = messages[0]["content"]
        items = [json.loads(line) for line in user_text.splitlines() if line.startswith("{")]
        results = [{"id": i["id"], "category": fake_category(i["description"])} for i in items]
        text = json.dumps({"results": results})
        # Rough token counts (about 4 characters per token) so the cost maths runs.
        usage = SimpleNamespace(
            input_tokens=(len(system) + len(user_text)) // 4, output_tokens=len(text) // 4
        )
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=usage,
        )


class FakeClient:
    """Looks like anthropic.Anthropic (client.messages.create) but never uses the network."""

    def __init__(self):
        self.messages = _FakeMessages()
