"""The hunt command line: argument handling and delegation only. No network."""
import json

import pytest

from exoplanets import _core, catalogs, cli, config
from exoplanets.review import build


def test_cli_refuses_debug_build(monkeypatch, capsys):
    monkeypatch.setattr(_core, "build_info", lambda: {"debug": True})
    called = []
    monkeypatch.setattr(catalogs, "fetch_catalogs", lambda day: called.append(day))
    assert cli.main(["catalogs"]) == 2
    assert not called and "debug build" in capsys.readouterr().err


def test_parse_sectors():
    assert cli.parse_sectors("1-3,7") == [1, 2, 3, 7]
    assert cli.parse_sectors("7,1-2,2") == [1, 2, 7]
    with pytest.raises(ValueError):
        cli.parse_sectors("x")


def test_review_writes_dossiers_for_keeps(monkeypatch, tmp_data):
    run = tmp_data / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "decisions.json").write_text(json.dumps({
        "a": {"verdict": "keep"}, "b": {"verdict": "reject"}, "c": {"verdict": "unsure"}}))
    built, written = [], []
    monkeypatch.setattr(build, "build_review", lambda d: built.append(d) or d / "review" / "index.html")
    monkeypatch.setattr(cli.dossier, "write_dossier", lambda d, i: written.append(i) or d / f"{i}.md")
    monkeypatch.setattr(_core, "build_info", lambda: {"debug": False})
    assert cli.main(["review", "r1"]) == 0
    assert built == [run] and written == ["a"]


def test_blindtest_run_needs_set_or_tics(monkeypatch):
    monkeypatch.setattr(_core, "build_info", lambda: {"debug": False})
    for argv in (["blindtest", "run"], ["blindtest", "run", "calib", "--tics", "1"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2
