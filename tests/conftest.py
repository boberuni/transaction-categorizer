"""Shared test helpers. Nothing here (or in any test) touches the network."""

import json
import socket
from types import SimpleNamespace

import anthropic
import httpx2
import pandas as pd
import pytest

from categorizer import config


@pytest.fixture(autouse=True)
def offline_and_isolated(monkeypatch, tmp_path):
    """Applied to every test:
    - any attempt to open a network connection fails loudly,
    - no real API key is visible (env var removed, and we run in an empty folder
      so the project's .env isn't read),
    - retry waits are zero so tests are fast.
    """

    def no_network(*args, **kwargs):
        raise RuntimeError("Tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "FIRST_RETRY_DELAY_SECONDS", 0.0)


def make_df(rows: list[tuple[str, float]]) -> pd.DataFrame:
    """A cleaned transactions DataFrame from (description, amount) pairs."""
    return pd.DataFrame(
        {
            "date": ["2026-01-01"] * len(rows),
            "description": [d for d, _ in rows],
            "amount": [float(a) for _, a in rows],
        }
    )


def fake_response(text: str, input_tokens: int = 100, output_tokens: int = 20):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def items_in(kwargs) -> list[dict]:
    """The transactions a create() call was asked about."""
    content = kwargs["messages"][0]["content"]
    return [json.loads(line) for line in content.splitlines() if line.startswith("{")]


class ScriptedClient:
    """A fake client whose behaviour is scripted call by call.

    Each step is either an exception to raise, or a function items -> answer text.
    When the script runs out, every item is answered with default_category.
    """

    def __init__(self, steps=None, default_category="Groceries"):
        self.steps = list(steps or [])
        self.default_category = default_category
        self.calls: list[list[dict]] = []
        self.messages = self  # so client.messages.create(...) works

    def create(self, **kwargs):
        items = items_in(kwargs)
        self.calls.append(items)
        step = self.steps.pop(0) if self.steps else None
        if isinstance(step, Exception):
            raise step
        if step is None:
            text = answer_all(items, self.default_category)
        else:
            text = step(items)
        return fake_response(text)


def answer_all(items, category="Groceries") -> str:
    return json.dumps({"results": [{"id": i["id"], "category": category} for i in items]})


# httpx2 is the HTTP library inside the anthropic SDK. We only use it to build
# realistic error objects; no request is ever sent.
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def server_error(status: int = 500) -> anthropic.APIStatusError:
    errors = {500: anthropic.InternalServerError, 429: anthropic.RateLimitError}
    return errors[status](
        "server error", response=httpx2.Response(status, request=REQUEST), body=None
    )


def connection_error() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(request=REQUEST)


def auth_error() -> anthropic.AuthenticationError:
    return anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx2.Response(401, request=REQUEST), body=None
    )
