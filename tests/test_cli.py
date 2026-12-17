import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from categorizer import cli
from tests.conftest import ScriptedClient, auth_error

TEST_SET = Path(__file__).parent.parent / "data" / "test_set.csv"


def write_csv(tmp_path, text, name="in.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_run_fake_writes_one_category_per_row(tmp_path, capsys):
    out = tmp_path / "out.csv"
    assert cli.main(["run", str(TEST_SET), "--fake", "--out", str(out)]) == 0
    result = pd.read_csv(out)
    assert len(result) == 150
    assert result["category"].notna().all()
    assert "FAKE MODEL" in capsys.readouterr().out


def test_run_default_output_path(tmp_path):
    path = write_csv(tmp_path, "date,description,amount\n2026-01-01,NETFLIX.COM,15.49\n")
    assert cli.main(["run", str(path), "--fake"]) == 0
    assert (tmp_path / "output" / "categorized.csv").is_file()  # tests run inside tmp_path


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "File not found"),
        ("", "empty"),
        ("date,description,amount\n", "no transactions"),
        ("date,amount\n2026-01-01,1\n", "missing column"),
        ("date,description,amount\n2026-01-01,A,twelve\n", "Could not read the amount"),
    ],
)
def test_run_input_errors_are_one_clear_line(tmp_path, capsys, content, message):
    path = tmp_path / "in.csv"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert cli.main(["run", str(path), "--fake"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ") and message in err
    assert "Traceback" not in err


def test_unwritable_output_is_a_clear_error(tmp_path, capsys):
    path = write_csv(tmp_path, "date,description,amount\n2026-01-01,A,1.00\n")
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, so it can't be used as a folder", encoding="utf-8")
    assert cli.main(["run", str(path), "--fake", "--out", str(blocker / "out.csv")]) == 1
    assert capsys.readouterr().err.startswith("Error: could not read or write a file")


def test_run_without_key_or_cache_explains_what_to_do(tmp_path, capsys):
    path = write_csv(tmp_path, "date,description,amount\n2026-01-01,A,1.00\n")
    assert cli.main(["run", str(path)]) == 1
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err and ".env" in err
    assert not (tmp_path / "output" / "categorized.csv").exists()


def test_rejected_key_is_never_printed(tmp_path, capsys, monkeypatch):
    secret = "sk-ant-secret-should-not-appear"
    (tmp_path / ".env").write_text(f"ANTHROPIC_API_KEY={secret}\n", encoding="utf-8")
    # Swap the real client for a scripted one that fails like a bad key would.
    monkeypatch.setattr(cli, "make_real_client", lambda: ScriptedClient([auth_error()]))
    path = write_csv(tmp_path, "date,description,amount\n2026-01-01,A,1.00\n")
    assert cli.main(["run", str(path)]) == 1
    captured = capsys.readouterr()
    assert "rejected" in captured.err
    assert secret not in captured.out + captured.err


def test_real_client_reads_key_from_dotenv_without_network(tmp_path):
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-test\n", encoding="utf-8")
    client, model = cli.get_client(fake=False)
    assert client is not None and model == "claude-haiku-5-5"
    assert client.max_retries == 0  # we do our own retries


def test_eval_fake_writes_to_output_not_reports(tmp_path, capsys):
    assert cli.main(["eval", "--csv", str(TEST_SET), "--fake"]) == 0
    assert list((tmp_path / "output").glob("fake-eval-*.md"))
    assert list((tmp_path / "output").glob("fake-eval-*.json"))
    assert not (tmp_path / "reports").exists()
    assert "NOT real results" in capsys.readouterr().out


def test_eval_without_key_fails_cleanly(tmp_path, capsys):
    assert cli.main(["eval", "--csv", str(TEST_SET)]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert not (tmp_path / "reports").exists()


def test_bad_arguments_exit_with_usage():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["run", "x.csv", "--prompt", "v9"])
    assert exit_info.value.code == 2
    with pytest.raises(SystemExit):
        cli.main([])


def test_python_dash_m_entry_point(tmp_path):
    path = write_csv(tmp_path, "date,description,amount\n2026-01-01,NETFLIX.COM,15.49\n")
    done = subprocess.run(
        [sys.executable, "-m", "categorizer", "run", str(path), "--fake"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Wrote" in done.stdout
