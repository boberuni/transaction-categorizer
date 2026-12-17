"""Generate the synthetic labelled test set: data/test_set.csv (150 rows).

Everything here is made up: merchant strings imitate the style of real bank
statements, but there are no real people or account numbers.

Sign convention (same as many card statements):
    positive amount = money leaving the account (purchases, bills, fees)
    negative amount = money coming in (refunds, pay, incoming transfers)

Labelling conventions (the "answer key" rules):
    - A refund gets the category of the original purchase (an Amazon refund is Shopping).
    - Paying your own credit card or moving money to savings is Transfers.
    - Phone and internet bills are Utilities.
    - Cash withdrawals are Other (we can't know what the cash was spent on).

Columns: date, description, amount, label, tags, notes.
"tags" and "notes" only exist to help a human review the labels; the
categorizer ignores them.

Run from the project folder:  uv run python scripts/make_test_set.py
"""

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 2027  # fixed seed so the file is identical every time
OUT_PATH = Path("data") / "test_set.csv"
START = date(2026, 1, 1)
DAYS = 90  # January to March 2026
MONTH_STARTS = [date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1)]

# (description, label, min amount, max amount) for one-off spending.
ONE_OFF = {
    "Groceries": [
        "WHOLEFDS MKT #10234 AUSTIN TX",
        "TRADER JOE'S #552  QPS",
        "KROGER #0421",
        "H-E-B #123 AUSTIN TX",
        "ALDI 64021",
        "SAFEWAY #1234",
    ],
    "Dining": [
        "SQ *BLUE BOTTLE COFFEE",
        "STARBUCKS STORE 12345",
        "CHIPOTLE 2291",
        "MCDONALD'S F1234",
        "DOORDASH*THAI PALACE",
        "TST* JOES PIZZA - DOWNTOWN",
        "UBER   *EATS PENDING",
        "GRUBHUB*SUSHIZONE",
        "PANERA BREAD #600123",
        "SWEETGREEN AUSTIN",
    ],
    "Transport": [
        "UBER *TRIP HELP.UBER.COM",
        "LYFT   *RIDE THU 8PM",
        "SHELL OIL 57444212",
        "CHEVRON 0091234",
        "CAPMETRO TRANSIT",
        "PARKMOBILE-1 PARKING",
        "EXXONMOBIL 4567",
    ],
    "Shopping": [
        "AMZN Mktp US*2K4LM1PQ0",
        "AMAZON.COM*RT5XY12Z3",
        "TARGET        00012345",
        "BEST BUY      00001234",
        "WALMART.COM 8009256278",
        "ETSY.COM - HANDMADEGOODS",
        "IKEA AUSTIN",
        "UNIQLO USA",
    ],
    "Health": [
        "CVS/PHARMACY #01234",
        "WALGREENS #1234",
        "QUEST DIAGNOSTICS",
        "UNIV HEALTH SVCS COPAY",
    ],
    "Transfers": [
        "ZELLE PAYMENT TO A SAMPLE",
        "VENMO *PAYMENT 1234567890",
        "ZELLE PAYMENT TO T EXAMPLE",
    ],
    "Fees": [
        "OVERDRAFT FEE",
        "FOREIGN TRANSACTION FEE",
        "NON-NETWORK ATM FEE",
        "LATE FEE - CREDIT CARD",
    ],
    "Other": [
        "ATM WITHDRAWAL 0012 MAIN ST",
        "USPS PO 4815162342",
        "CHECK #1043",
        "TX DPS DRIVER LICENSE RENEW",
        "FEDEX OFFICE 1234",
        "CITY OF AUSTIN PARKING CITATION",
    ],
}

AMOUNT_RANGES = {
    "Groceries": (12, 140),
    "Dining": (4, 55),
    "Transport": (3, 60),
    "Shopping": (9, 180),
    "Health": (5, 90),
    "Transfers": (15, 150),
    "Fees": (2.5, 35),
    "Other": (8, 120),
}

# How many one-off rows of each category to draw.
ONE_OFF_COUNTS = {
    "Groceries": 18,
    "Dining": 20,
    "Transport": 13,
    "Shopping": 12,
    "Health": 5,
    "Transfers": 7,
    "Fees": 4,
    "Other": 6,
}

# Monthly charges: (description, label, amount or None for "varies", tags, note).
MONTHLY = [
    ("APPFOLIO *AVALON APTS RENT", "Rent", 1450.00, "monthly", ""),
    ("COMCAST CABLE COMM 800-266-2278", "Utilities", 79.99, "monthly", "internet bill"),
    ("AUSTIN ENERGY  UTIL PMT", "Utilities", None, "monthly", ""),
    ("T-MOBILE  AUTOPAY", "Utilities", 45.00, "monthly", "phone bill"),
    ("NETFLIX.COM 866-579-7172 CA", "Subscriptions", 15.49, "monthly", ""),
    ("SPOTIFY USA 877-778-1161", "Subscriptions", 11.99, "monthly", ""),
    ("OPENAI *CHATGPT SUBSCR", "Subscriptions", 20.00, "monthly", ""),
    (
        "APPLE.COM/BILL 866-712-7753",
        "Subscriptions",
        2.99,
        "monthly|ambiguous",
        "could be an app purchase (Shopping); small fixed monthly amount suggests iCloud",
    ),
    (
        "AMAZON PRIME*1A2B3C4D5",
        "Subscriptions",
        14.99,
        "monthly|ambiguous",
        "Amazon, but a membership fee, not a purchase",
    ),
    (
        "PLANET FITNESS CLUB FEES",
        "Health",
        24.99,
        "monthly|ambiguous",
        "gym: could be Subscriptions; 'FEES' in the name could suggest Fees",
    ),
    ("ONLINE TRANSFER TO SAV XXXXXX4821", "Transfers", 200.00, "monthly", "to own savings"),
    ("DISCOVER E-PAYMENT 0421", "Transfers", 300.00, "monthly", "paying own credit card"),
]

# Fortnightly pay (negative = money in).
PAYDAYS = [date(2026, 1, 9) + timedelta(days=14 * i) for i in range(6)]
PAYROLL = "NORTHFIELD UNIV PAYROLL DIRECT DEP"

# Refunds of earlier purchases: (description, label of the original purchase).
REFUNDS = [
    ("AMZN Mktp US*RETURN 7Q2", "Shopping"),
    ("TARGET        00012345 REFUND", "Shopping"),
    ("BEST BUY      00001234 RETURN", "Shopping"),
    ("UBER *TRIP REFUND", "Transport"),
    ("DOORDASH*THAI PALACE REFUND", "Dining"),
    ("CVS/PHARMACY #01234 RETURN", "Health"),
]

# Genuinely ambiguous one-offs: (description, label, amount, note).
# Negative amounts are money coming in.
AMBIGUOUS = [
    ("AMZN FRESH*2K7AB1", "Groceries", 64.12, "Amazon, but the Fresh grocery service"),
    ("COSTCO WHSE #0123", "Groceries", 132.48, "warehouse store: groceries or shopping"),
    ("COSTCO WHSE #0123", "Groceries", 88.03, "warehouse store: groceries or shopping"),
    ("SQ *GREEN ACRES FARMSTAND", "Groceries", 18.50, "Square merchant: market stall or food"),
    ("WALMART SUPERCENTER #1234", "Groceries", 57.36, "sells food and goods"),
    ("7-ELEVEN 33012", "Dining", 6.45, "snack, fuel or groceries"),
    ("PAYPAL *STEAMGAMES", "Shopping", 29.99, "games: Shopping or Other"),
    ("VENMO CASHOUT", "Transfers", -85.00, "money in: moving own Venmo balance"),
    ("MOBILE DEPOSIT CHECK", "Income", -250.00, "money in: could be a gift or a transfer"),
    ("INTEREST PAYMENT", "Income", -0.42, "tiny interest credit"),
]

INCOME_ONE_OFF = [("IRS TREAS 310 TAX REF", "Income", -612.00)]

N_DUPLICATES = 4


def money(rng: random.Random, low: float, high: float) -> float:
    return round(rng.uniform(low, high), 2)


def format_amount(rng: random.Random, amount: float) -> str:
    """Write the amount the way messy bank exports do: plain, with $ and commas,
    with stray spaces, and negatives sometimes in (parentheses)."""
    style = rng.random()
    text = f"{abs(amount):,.2f}" if style < 0.3 else f"{abs(amount):.2f}"
    if style < 0.2:
        text = "$" + text
    if amount < 0:
        text = f"({text})" if rng.random() < 0.5 else "-" + text
    if rng.random() < 0.1:
        text = f" {text}  "
    return text


def messy_description(rng: random.Random, text: str) -> str:
    """Sometimes add stray whitespace, like real exports do."""
    if rng.random() < 0.1:
        return f"  {text}   "
    return text


def build_rows(rng: random.Random) -> list[dict]:
    rows = []

    def add(day: date, description: str, amount: float, label: str, tags: str, notes: str):
        rows.append(
            {
                "date": day.isoformat(),
                "description": description,
                "amount": amount,
                "label": label,
                "tags": tags,
                "notes": notes,
            }
        )

    def random_day() -> date:
        return START + timedelta(days=rng.randrange(DAYS))

    for month_start in MONTH_STARTS:
        for description, label, amount, tags, note in MONTHLY:
            day = month_start + timedelta(days=rng.randrange(0, 5))
            value = amount if amount is not None else money(rng, 55, 95)
            add(day, description, value, label, tags, note)
        # The bank waived the service fee in February.
        if month_start.month != 2:
            add(month_start + timedelta(days=27), "MONTHLY SERVICE FEE", 12.00, "Fees", "", "")

    for payday in PAYDAYS:
        add(payday, PAYROLL, -money(rng, 1200, 1350), "Income", "", "")

    one_off_start = len(rows)
    for label, count in ONE_OFF_COUNTS.items():
        low, high = AMOUNT_RANGES[label]
        for _ in range(count):
            description = rng.choice(ONE_OFF[label])
            add(random_day(), description, money(rng, low, high), label, "", "")
    one_off_rows = rows[one_off_start:]

    for description, label, amount in INCOME_ONE_OFF:
        add(random_day(), description, amount, label, "", "")

    for description, label in REFUNDS:
        add(random_day(), description, -money(rng, 8, 60), label, "refund", "")

    for description, label, amount, note in AMBIGUOUS:
        add(random_day(), description, amount, label, "ambiguous", note)

    # Duplicate charges: the same merchant, amount and day appearing twice.
    for original in rng.sample(one_off_rows, N_DUPLICATES):
        copy = dict(original, tags="duplicate", notes="same charge twice on one day")
        rows.append(copy)

    return rows


def main() -> None:
    rng = random.Random(SEED)
    rows = build_rows(rng)
    df = pd.DataFrame(rows)
    # Sort by date like a statement. A stable sort keeps the order of same-day rows
    # fixed, so the file is byte-for-byte the same on every run.
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    df["amount"] = [format_amount(rng, a) for a in df["amount"]]
    df["description"] = [messy_description(rng, d) for d in df["description"]]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
