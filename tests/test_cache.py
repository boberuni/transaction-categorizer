import pytest

from categorizer.cache import Cache


def test_round_trip_and_key_parts(tmp_path):
    cache = Cache(tmp_path / "sub" / "c.sqlite")
    cache.put({"h1": "Dining", "h2": "Rent"}, "m1", "v1")
    assert cache.get(["h1", "h2", "h3"], "m1", "v1") == {"h1": "Dining", "h2": "Rent"}
    # Model and prompt version are part of the key.
    assert cache.get(["h1"], "m2", "v1") == {}
    assert cache.get(["h1"], "m1", "v2") == {}
    cache.close()


def test_survives_reopen(tmp_path):
    path = tmp_path / "c.sqlite"
    first = Cache(path)
    first.put({"h1": "Dining"}, "m", "v1")
    first.close()
    second = Cache(path)
    assert second.get(["h1"], "m", "v1") == {"h1": "Dining"}
    second.close()


def test_rejects_unknown_category_and_writes_nothing():
    cache = Cache(":memory:")
    with pytest.raises(ValueError):
        cache.put({"h1": "Dining", "h2": "Crypto"}, "m", "v1")
    assert cache.get(["h1", "h2"], "m", "v1") == {}


def test_overwrite_same_key():
    cache = Cache(":memory:")
    cache.put({"h1": "Dining"}, "m", "v1")
    cache.put({"h1": "Groceries"}, "m", "v1")
    assert cache.get(["h1"], "m", "v1") == {"h1": "Groceries"}
