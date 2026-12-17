import pytest

from categorizer.errors import InputError
from categorizer.loader import load_transactions, parse_amount


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12.50", 12.5),
        ("$1,234.50", 1234.5),
        ("(12.00)", -12.0),
        ("($250.00)", -250.0),
        ("-$1,238.73", -1238.73),
        ("$-5", -5.0),
        ("  45.10  ", 45.1),
        ("+3", 3.0),
        (".50", 0.5),
        ("1,234", 1234.0),
        ("$ 1,000,000.00", 1_000_000.0),
    ],
)
def test_parse_amount_handles_messy_formats(raw, expected):
    assert parse_amount(raw) == expected


@pytest.mark.parametrize("raw", ["", "abc", "$", "12.3.4", "1.234,50", "12,34", "1,2345.00", "--5"])
def test_parse_amount_rejects_garbage(raw):
    with pytest.raises(ValueError):
        parse_amount(raw)


def write(tmp_path, text, name="in.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_load_cleans_whitespace_headers_and_amounts(tmp_path):
    path = write(
        tmp_path,
        " Date , Description ,AMOUNT,label\n"
        '2026-01-01,  NETFLIX.COM   866  ,"$1,234.50",Subscriptions\n'
        "2026-01-02,REFUND  STORE,(12.00),Shopping\n"
        ",,,\n",
    )
    df = load_transactions(path)
    assert list(df["description"]) == ["NETFLIX.COM 866", "REFUND STORE"]
    assert list(df["amount"]) == [1234.5, -12.0]
    assert list(df["label"]) == ["Subscriptions", "Shopping"]
    assert len(df) == 2  # the blank ",,," row is dropped


def test_load_accepts_excel_bom(tmp_path):
    path = tmp_path / "bom.csv"
    path.write_bytes("date,description,amount\n2026-01-01,SHOP,1.00\n".encode("utf-8-sig"))
    assert list(load_transactions(path).columns[:3]) == ["date", "description", "amount"]


def test_empty_file_gives_clear_error(tmp_path):
    with pytest.raises(InputError, match="empty"):
        load_transactions(write(tmp_path, ""))


def test_header_only_gives_clear_error(tmp_path):
    with pytest.raises(InputError, match="no transactions"):
        load_transactions(write(tmp_path, "date,description,amount\n"))


def test_missing_column_is_named(tmp_path):
    with pytest.raises(InputError, match="missing column\\(s\\): amount"):
        load_transactions(write(tmp_path, "date,description\n2026-01-01,SHOP\n"))


def test_missing_file(tmp_path):
    with pytest.raises(InputError, match="not found"):
        load_transactions(tmp_path / "nope.csv")


def test_bad_amount_reports_spreadsheet_row(tmp_path):
    path = write(tmp_path, "date,description,amount\n2026-01-01,A,1.00\n2026-01-02,B,lots\n")
    with pytest.raises(InputError, match="row\\(s\\) 3"):
        load_transactions(path)


def test_empty_description_is_an_error(tmp_path):
    with pytest.raises(InputError, match="Empty description"):
        load_transactions(write(tmp_path, "date,description,amount\n2026-01-01,  ,1.00\n"))


def test_real_test_set_loads(tmp_path):
    from pathlib import Path

    path = Path(__file__).parent.parent / "data" / "test_set.csv"
    df = load_transactions(path)
    assert len(df) == 150
    assert df["amount"].dtype == float
