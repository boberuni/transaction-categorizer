"""Run the real anthropic SDK client against a mock HTTP transport (no network).

This checks that the request we build is accepted by the real SDK and has the
shape the API expects, and that real SDK errors are retried or reported as planned.
"""

import json

import anthropic
import httpx2
import pytest

from categorizer.cache import Cache
from categorizer.categorize import categorize
from categorizer.errors import ApiFailedError
from tests.conftest import make_df


def message_json(text: str) -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 321, "output_tokens": 12},
    }


def sdk_client(responses: list[httpx2.Response], requests: list) -> anthropic.Anthropic:
    """A real SDK client whose HTTP layer returns the given responses in order."""

    def handler(request):
        requests.append(json.loads(request.content))
        return responses.pop(0)

    transport = httpx2.MockTransport(handler)
    return anthropic.Anthropic(
        api_key="sk-test", max_retries=0, http_client=httpx2.Client(transport=transport)
    )


def test_request_shape_and_usage_from_response():
    requests = []
    answer = json.dumps({"results": [{"id": 0, "category": "Dining"}]})
    client = sdk_client([httpx2.Response(200, json=message_json(answer))], requests)
    categories, stats = categorize(
        make_df([("STARBUCKS", 4.5)]), client, "claude-haiku-5-5", "v2", Cache(":memory:")
    )
    assert list(categories) == ["Dining"]
    assert (stats.input_tokens, stats.output_tokens) == (321, 12)

    body = requests[0]
    assert body["model"] == "claude-haiku-5-5"
    schema = body["output_config"]["format"]["schema"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "Dining" in schema["properties"]["results"]["items"]["properties"]["category"]["enum"]
    assert '"description": "STARBUCKS"' in body["messages"][0]["content"]


def test_real_sdk_server_error_is_retried():
    requests = []
    answer = json.dumps({"results": [{"id": 0, "category": "Rent"}]})
    responses = [
        httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error"}}),
        httpx2.Response(200, json=message_json(answer)),
    ]
    client = sdk_client(responses, requests)
    categories, stats = categorize(make_df([("RENT", 1000)]), client, "m", "v1", Cache(":memory:"))
    assert list(categories) == ["Rent"] and stats.requests == 2


def test_real_sdk_auth_error_is_reported_not_retried():
    requests = []
    error = {"type": "error", "error": {"type": "authentication_error", "message": "invalid"}}
    client = sdk_client([httpx2.Response(401, json=error)], requests)
    with pytest.raises(ApiFailedError, match="rejected"):
        categorize(make_df([("A", 1)]), client, "m", "v1", Cache(":memory:"))
    assert len(requests) == 1
