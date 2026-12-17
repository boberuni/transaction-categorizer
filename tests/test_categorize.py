import json

import pytest

from categorizer import config
from categorizer.cache import Cache
from categorizer.categorize import UNCATEGORIZED, categorize, transaction_hash
from categorizer.errors import ApiFailedError, MissingApiKeyError
from tests.conftest import (
    ScriptedClient,
    answer_all,
    auth_error,
    connection_error,
    make_df,
    server_error,
)


def test_one_category_per_row_in_order_and_duplicates_share_a_call():
    df = make_df([("A", 1), ("B", 2), ("A", 1), ("C", 3)])
    client = ScriptedClient()
    categories, stats = categorize(df, client, "m", "v1", Cache(":memory:"))
    assert list(categories) == ["Groceries"] * 4
    assert list(categories.index) == list(df.index)
    assert stats.rows == 4 and stats.unique == 3 and stats.sent_to_api == 3
    assert [len(call) for call in client.calls] == [3]  # the duplicate "A" was sent once


def test_batches_respect_batch_size(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 2)
    df = make_df([(f"T{i}", i) for i in range(5)])
    client = ScriptedClient()
    _, stats = categorize(df, client, "m", "v1", Cache(":memory:"))
    assert [len(call) for call in client.calls] == [2, 2, 1]
    assert stats.requests == 3


def test_second_run_is_free_thanks_to_cache():
    df = make_df([("A", 1), ("B", 2)])
    cache = Cache(":memory:")
    categorize(df, ScriptedClient(), "m", "v1", cache)
    client = ScriptedClient()
    categories, stats = categorize(df, client, "m", "v1", cache)
    assert client.calls == []
    assert stats.from_cache == 2 and stats.sent_to_api == 0 and stats.input_tokens == 0
    # A different prompt version is a different cache key, so it asks again.
    categorize(df, client, "m", "v2", cache)
    assert len(client.calls) == 1


def test_read_cache_false_asks_again():
    df = make_df([("A", 1)])
    cache = Cache(":memory:")
    categorize(df, ScriptedClient(), "m", "v1", cache)
    client = ScriptedClient()
    _, stats = categorize(df, client, "m", "v1", cache, read_cache=False)
    assert len(client.calls) == 1 and stats.from_cache == 0


def test_cache_key_is_description_and_amount():
    assert transaction_hash("A", 1) == transaction_hash("A", 1.0)
    assert transaction_hash("A", 1) != transaction_hash("A", -1)
    assert transaction_hash("A", 1) != transaction_hash("B", 1)


def test_missing_answers_are_asked_again():
    df = make_df([("A", 1), ("B", 2), ("C", 3)])

    def only_first(items):  # the model "forgets" all but the first item
        return json.dumps({"results": [{"id": items[0]["id"], "category": "Rent"}]})

    client = ScriptedClient([only_first])
    categories, stats = categorize(df, client, "m", "v1", Cache(":memory:"))
    assert list(categories) == ["Rent", "Groceries", "Groceries"]
    assert [len(call) for call in client.calls] == [3, 2]  # second call: just the missing two
    assert stats.unanswered == 0


def test_invalid_category_never_reaches_output_or_cache():
    df = make_df([("A", 1)])
    cache = Cache(":memory:")

    def bad(items):  # a category that isn't in the list
        return json.dumps({"results": [{"id": 0, "category": "Crypto"}]})

    client = ScriptedClient([bad] * config.MAX_ATTEMPTS)
    categories, stats = categorize(df, client, "m", "v1", cache)
    assert list(categories) == [UNCATEGORIZED]
    assert stats.unanswered == 1
    assert len(client.calls) == config.MAX_ATTEMPTS
    assert cache.get([transaction_hash("A", 1)], "m", "v1") == {}


def test_api_error_is_retried_then_succeeds():
    df = make_df([("A", 1), ("B", 2)])
    client = ScriptedClient([server_error(500), connection_error()])
    categories, stats = categorize(df, client, "m", "v1", Cache(":memory:"))
    assert list(categories) == ["Groceries", "Groceries"]
    assert stats.requests == 3


def test_api_error_mid_run_keeps_cache_consistent_and_rerun_resumes(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 2)
    df = make_df([("A", 1), ("B", 2), ("C", 3), ("D", 4), ("A", 1)])
    cache = Cache(":memory:")
    # Batch 1 works; batch 2 fails on every attempt.

    def dining(items):
        return answer_all(items, "Dining")

    client = ScriptedClient([dining] + [server_error(500)] * config.MAX_ATTEMPTS)
    with pytest.raises(ApiFailedError, match="2 of 4"):
        categorize(df, client, "m", "v1", cache)
    hashes = [transaction_hash(d, a) for d, a in zip(df["description"], df["amount"], strict=True)]
    assert cache.get(hashes, "m", "v1") == {hashes[0]: "Dining", hashes[1]: "Dining"}

    # The rerun only asks about the two that failed, and returns exactly one row per input.
    client = ScriptedClient(default_category="Rent")
    categories, stats = categorize(df, client, "m", "v1", cache)
    assert [len(call) for call in client.calls] == [2]
    assert list(categories) == ["Dining", "Dining", "Rent", "Rent", "Dining"]
    assert len(categories) == len(df)


def test_partial_answers_are_cached_even_if_the_retry_fails():
    df = make_df([("A", 1), ("B", 2)])
    cache = Cache(":memory:")

    def first_only(items):
        return json.dumps({"results": [{"id": 0, "category": "Rent"}]})

    client = ScriptedClient([first_only] + [server_error(500)] * 3)
    with pytest.raises(ApiFailedError, match="1 of 2"):
        categorize(df, client, "m", "v1", cache)
    assert cache.get([transaction_hash("A", 1)], "m", "v1") == {transaction_hash("A", 1): "Rent"}


def test_auth_error_is_not_retried():
    client = ScriptedClient([auth_error()])
    with pytest.raises(ApiFailedError, match="rejected"):
        categorize(make_df([("A", 1)]), client, "m", "v1", Cache(":memory:"))
    assert len(client.calls) == 1


def test_no_key_and_no_cache_gives_clear_message():
    with pytest.raises(MissingApiKeyError, match="ANTHROPIC_API_KEY"):
        categorize(make_df([("A", 1)]), None, "m", "v1", Cache(":memory:"))


def test_no_key_is_fine_when_everything_is_cached():
    df = make_df([("A", 1)])
    cache = Cache(":memory:")
    categorize(df, ScriptedClient(), "m", "v1", cache)
    categories, _ = categorize(df, None, "m", "v1", cache)
    assert list(categories) == ["Groceries"]


def test_token_usage_is_summed():
    df = make_df([("A", 1)])
    client = ScriptedClient([server_error(500)])  # failed call has no usage
    _, stats = categorize(df, client, "m", "v1", Cache(":memory:"))
    assert (stats.input_tokens, stats.output_tokens) == (100, 20)


def test_unknown_prompt_version_fails_before_calling():
    client = ScriptedClient()
    with pytest.raises(ValueError):
        categorize(make_df([("A", 1)]), client, "m", "v9", Cache(":memory:"))
    assert client.calls == []
