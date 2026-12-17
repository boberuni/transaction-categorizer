"""The core loop: cache lookup, batching, API calls with retries, and saving answers."""

import hashlib
import time
from dataclasses import dataclass

import anthropic
import pandas as pd

from categorizer import config
from categorizer.cache import Cache
from categorizer.errors import ApiFailedError, MissingApiKeyError
from categorizer.llm import answer_schema, is_retryable, parse_answers, response_text
from categorizer.prompts import system_prompt, user_message

# Written in the output when the model never gave a valid answer for a row.
# Deliberately not in CATEGORIES, so it always counts as wrong in the eval
# and is never saved to the cache (a rerun will ask again).
UNCATEGORIZED = "UNCATEGORIZED"


@dataclass
class RunStats:
    rows: int = 0  # rows in the CSV
    unique: int = 0  # distinct (description, amount) pairs; duplicates share one answer
    from_cache: int = 0  # distinct pairs answered by the cache
    sent_to_api: int = 0  # distinct pairs we asked the model about
    unanswered: int = 0  # distinct pairs with no valid answer after all attempts
    requests: int = 0  # API calls made, including retries
    input_tokens: int = 0
    output_tokens: int = 0
    api_seconds: float = 0.0  # wall-clock time spent on API work, including retry waits


def transaction_hash(description: str, amount: float) -> str:
    """Hash exactly what the model sees (description and amount), so a cached
    answer is always an answer to the same question."""
    return hashlib.sha256(f"{description}|{amount:.2f}".encode()).hexdigest()


def categorize(
    df: pd.DataFrame,
    client,
    model: str,
    prompt_version: str,
    cache: Cache,
    read_cache: bool = True,
) -> tuple[pd.Series, RunStats]:
    """Return one category per row of df (same order and index) plus run statistics.

    client is anthropic.Anthropic, FakeClient, or None when there is no API key.
    read_cache=False ignores old answers (to re-measure speed and cost) but still
    saves the new ones.
    """
    system_prompt(prompt_version)  # fail fast on an unknown version, before any API call
    stats = RunStats(rows=len(df))
    hashes = [transaction_hash(d, a) for d, a in zip(df["description"], df["amount"], strict=True)]

    # One entry per distinct input. dict keeps insertion order, so batches are stable.
    inputs: dict[str, dict] = {}
    for h, description, amount in zip(hashes, df["description"], df["amount"], strict=True):
        inputs.setdefault(h, {"description": description, "amount": amount})
    stats.unique = len(inputs)

    answers = cache.get(list(inputs), model, prompt_version) if read_cache else {}
    stats.from_cache = len(answers)
    todo = [h for h in inputs if h not in answers]
    stats.sent_to_api = len(todo)

    if todo and client is None:
        raise MissingApiKeyError(
            f"{len(todo)} transaction(s) are not in the cache and no API key was found. "
            "Set ANTHROPIC_API_KEY in your environment or in a .env file in the project "
            "folder (see .env.example), or use --fake for an offline test run."
        )

    start = time.perf_counter()
    try:
        for i in range(0, len(todo), config.BATCH_SIZE):
            batch = {h: inputs[h] for h in todo[i : i + config.BATCH_SIZE]}
            _categorize_batch(client, model, prompt_version, batch, cache, stats, answers)
    except anthropic.APIError as error:
        done = sum(1 for h in todo if h in answers)
        raise ApiFailedError(
            f"{_describe(error)} {done} of {len(todo)} new transaction(s) were answered and "
            "saved to the cache before this, so rerunning continues where it stopped."
        ) from error
    stats.api_seconds = time.perf_counter() - start

    stats.unanswered = sum(1 for h in todo if h not in answers)
    # Build the result from the original rows, so it always has exactly one
    # category per input row: nothing lost, nothing duplicated.
    categories = pd.Series(
        [answers.get(h, UNCATEGORIZED) for h in hashes], index=df.index, name="category"
    )
    return categories, stats


def _categorize_batch(client, model, prompt_version, batch, cache, stats, answers) -> None:
    """Ask about one batch, retrying API errors and re-asking for missing answers.

    batch is {hash: {"description": ..., "amount": ...}}. Every valid answer is
    added to the shared answers dict and saved to the cache straight away, so an
    error later in the run doesn't lose it.
    """
    pending = list(batch)  # hashes still waiting for an answer
    for attempt in range(1, config.MAX_ATTEMPTS + 1):
        # Ids are positions in this request; the model answers by id, so order doesn't matter.
        items = [{"id": i, **batch[h]} for i, h in enumerate(pending)]
        stats.requests += 1
        try:
            response = client.messages.create(
                model=model,
                max_tokens=config.MAX_TOKENS,
                system=system_prompt(prompt_version),
                messages=[{"role": "user", "content": user_message(items)}],
                output_config={"format": {"type": "json_schema", "schema": answer_schema()}},
            )
        except anthropic.APIError as error:
            if not is_retryable(error) or attempt == config.MAX_ATTEMPTS:
                raise
            time.sleep(config.FIRST_RETRY_DELAY_SECONDS * 2 ** (attempt - 1))
            continue

        # Usage comes from the API response itself, so the cost is what was billed.
        stats.input_tokens += response.usage.input_tokens
        stats.output_tokens += response.usage.output_tokens

        by_id = parse_answers(response_text(response), expected_ids=set(range(len(items))))
        new = {pending[i]: category for i, category in by_id.items()}
        cache.put(new, model, prompt_version)
        answers.update(new)
        pending = [h for h in pending if h not in new]
        if not pending:
            break
        # Some answers were missing or invalid: loop round and ask again for just those.


def _describe(error: anthropic.APIError) -> str:
    """A short, key-free explanation of an API error."""
    if isinstance(error, anthropic.AuthenticationError):
        return "The API key was rejected (401). Check ANTHROPIC_API_KEY."
    if isinstance(error, anthropic.APIStatusError):
        return f"The API returned HTTP {error.status_code}: {error.message}."
    return f"Could not reach the API ({error.__class__.__name__}) after retrying."
