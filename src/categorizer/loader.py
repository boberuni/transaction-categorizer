"""Load a bank-statement CSV and clean it with pandas."""

import re
from pathlib import Path

import pandas as pd

from categorizer.errors import InputError

REQUIRED_COLUMNS = ["date", "description", "amount"]

# After removing "$", spaces and the sign, what's left must look like 12, 12.5, .50
# or 1,234.50. Commas are only allowed as thousands separators, so a European
# "1.234,50" is rejected instead of silently becoming 1.23.
NUMBER_PATTERN = re.compile(r"\d{1,3}(,\d{3})+(\.\d*)?|\d+(\.\d*)?|\.\d+")


def parse_amount(raw: str) -> float:
    """Turn messy amount text into a number.

    Handles "$1,234.50", "(12.00)" (accounting style for negative), "-$5", "+3"
    and stray spaces. Raises ValueError for anything else.
    """
    text = str(raw).strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1]
    text = text.replace("$", "").replace(" ", "")
    if text.startswith("-"):
        negative = not negative  # "(-5)" would be a double negative, so flip, don't set
        text = text[1:]
    elif text.startswith("+"):
        text = text[1:]
    if not NUMBER_PATTERN.fullmatch(text):
        raise ValueError(f"not an amount: {raw!r}")
    value = round(float(text.replace(",", "")), 2)
    return -value if negative else value


def load_transactions(path: Path | str) -> pd.DataFrame:
    """Read the CSV, check the columns and return a clean DataFrame.

    Output columns: date (text), description (text), amount (float), plus any
    other columns the file had (for example "label" in the test set).
    """
    path = Path(path)
    if not path.is_file():
        raise InputError(f"File not found: {path}")
    try:
        # dtype=str: read everything as text first, so we decide how to clean it.
        # keep_default_na=False: an empty cell stays "" instead of becoming NaN.
        # utf-8-sig: also accepts the invisible BOM that Excel adds on Windows.
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as error:
        raise InputError(f"{path} is empty: it needs a header row and transactions.") from error
    except pd.errors.ParserError as error:
        raise InputError(f"{path} is not a valid CSV: {error}") from error
    except UnicodeDecodeError as error:
        raise InputError(f"{path} is not UTF-8 text. Re-save it as 'CSV UTF-8'.") from error

    # Accept " Amount " as well as "amount".
    df.columns = [str(column).strip().lower() for column in df.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise InputError(
            f"{path} is missing column(s): {', '.join(missing)}. "
            f"Needed: {', '.join(REQUIRED_COLUMNS)}."
        )

    # Strip stray whitespace everywhere, and squeeze runs of spaces inside descriptions.
    for column in df.columns:
        df[column] = df[column].str.strip()
    df["description"] = df["description"].str.replace(r"\s+", " ", regex=True)

    # Drop rows where all required cells are blank (e.g. ",," lines at the end of exports).
    blank = (df[REQUIRED_COLUMNS] == "").all(axis=1)
    df = df[~blank]
    if df.empty:
        raise InputError(f"{path} has no transactions (only a header row).")

    # Row numbers as a spreadsheet shows them: the header is row 1.
    def rows(mask: pd.Series) -> str:
        numbers = [str(index + 2) for index in df.index[mask]]
        return ", ".join(numbers[:10]) + (" ..." if len(numbers) > 10 else "")

    no_description = df["description"] == ""
    if no_description.any():
        raise InputError(f"Empty description on row(s) {rows(no_description)}.")

    amounts = []
    bad = []
    for index, raw in df["amount"].items():
        try:
            amounts.append(parse_amount(raw))
        except ValueError:
            amounts.append(None)
            bad.append(index)
    if bad:
        raise InputError(f"Could not read the amount on row(s) {rows(df.index.isin(bad))}.")

    df = df.assign(amount=amounts)
    df["amount"] = df["amount"].astype(float)
    return df.reset_index(drop=True)
