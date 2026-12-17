import json

from categorizer import config
from categorizer.llm import (
    FakeClient,
    answer_schema,
    cost_usd,
    is_retryable,
    parse_answers,
    read_api_key,
)
from tests.conftest import auth_error, connection_error, server_error


def test_parse_answers_happy_path():
    text = json.dumps({"results": [{"id": 0, "category": "Dining"}, {"id": 1, "category": "Rent"}]})
    assert parse_answers(text, {0, 1}) == {0: "Dining", 1: "Rent"}


def test_parse_answers_drops_what_it_cannot_trust():
    text = json.dumps(
        {
            "results": [
                {"id": 0, "category": "Crypto"},  # not in the list
                {"id": 1, "category": "Dining"},
                {"id": 1, "category": "Rent"},  # second answer for id 1: first wins
                {"id": 7, "category": "Dining"},  # id we never sent
                {"id": True, "category": "Dining"},  # bool is not an id
                {"id": 2.0, "category": "Dining"},  # float is not an id
                "junk",
            ]
        }
    )
    assert parse_answers(text, {0, 1, 2}) == {1: "Dining"}


def test_parse_answers_bad_json_or_shape():
    assert parse_answers("not json", {0}) == {}
    assert parse_answers("[]", {0}) == {}
    assert parse_answers('{"results": "x"}', {0}) == {}


def test_schema_restricts_categories_to_the_list():
    item = answer_schema()["properties"]["results"]["items"]
    assert item["properties"]["category"]["enum"] == config.CATEGORIES


def test_retryable_errors():
    assert is_retryable(server_error(500))
    assert is_retryable(server_error(429))
    assert is_retryable(connection_error())
    assert not is_retryable(auth_error())
    assert not is_retryable(ValueError("x"))


def test_cost_maths():
    # 1M input tokens at $0.10 + 1M output at $0.50 = $0.60 for Haiku 5.5
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == 0.60
    assert cost_usd("claude-haiku-5-5", 2_000, 400) == (2_000 * 0.10 + 400 * 0.50) / 1e6
    assert cost_usd("unknown-model", 10, 10) is None


def test_read_api_key_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", " sk-test ")
    assert read_api_key(tmp_path / ".env") == "sk-test"


def test_read_api_key_from_dotenv(tmp_path):
    env = tmp_path / ".env"
    env.write_text('# comment\nexport ANTHROPIC_API_KEY="sk-from-file"\n', encoding="utf-8")
    assert read_api_key(env) == "sk-from-file"


def test_read_api_key_missing_or_blank(tmp_path):
    assert read_api_key(tmp_path / ".env") is None
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    assert read_api_key(env) is None


def test_fake_client_answers_every_item():
    user = 'x\n{"id": 0, "description": "NETFLIX.COM", "amount": 15.49}\n'
    user += '{"id": 1, "description": "MYSTERY", "amount": 1.0}'
    response = FakeClient().messages.create(
        model="fake-model",
        max_tokens=10,
        system="s",
        messages=[{"role": "user", "content": user}],
        output_config={},
    )
    data = json.loads(response.content[0].text)
    assert data["results"] == [
        {"id": 0, "category": "Subscriptions"},
        {"id": 1, "category": "Other"},
    ]
    assert response.usage.input_tokens > 0
