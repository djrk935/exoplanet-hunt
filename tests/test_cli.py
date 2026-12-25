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
    assert cli.main(["review", "r1", "--dossiers-only"]) == 0
    assert built == [run] and written == ["a", "a"]


def test_blindtest_run_needs_set_or_tics(monkeypatch):
    monkeypatch.setattr(_core, "build_info", lambda: {"debug": False})
    for argv in (["blindtest", "run"], ["blindtest", "run", "calib", "--tics", "1"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2


def test_score_reads_runs_only_under_data_runs(monkeypatch, tmp_data, capsys):
    monkeypatch.setattr(_core, "build_info", lambda: {"debug": False})
    calls = []

    def fake_score(set_name, run_id):
        calls.append((set_name, run_id))
        (tmp_data / "runs" / run_id / "report.md").write_text("# Report\n\n| target |\n\n## Planets\n\nlater\n")

    monkeypatch.setattr(cli.blindtest, "score", fake_score)
    outside = tmp_data / "elsewhere" / "r1"
    outside.mkdir(parents=True)
    (tmp_data / "runs" / "r1").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        cli.main(["blindtest", "score", "calib", str(outside)])
    assert e.value.code == 2 and not calls
    assert cli.main(["blindtest", "score", "calib", "r1"]) == 0
    assert calls == [("calib", "r1")]
    out = capsys.readouterr().out
    assert "| target |" in out and "later" not in out


def test_hunt_select_and_run(monkeypatch, capsys):
    monkeypatch.setattr(_core, "build_info", lambda: {"debug": False})
    seen = []
    monkeypatch.setattr(cli.hunt, "select", lambda *a, **k: seen.append(("select", a, k)) or
                        {"n_stars": 1000, "n_files": 20000, "gb": 39.2})
    monkeypatch.setattr(cli.hunt, "run", lambda *a, **k: seen.append(("run", a, k)) or config.DATA_DIR / "runs" / "h")
    assert cli.main(["hunt", "select"]) == 0
    assert seen[-1] == ("select", (), dict(min_sectors=10, max_tmag=13.0, limit=1000, seed=cli.hunt.DEFAULT_SEED))
    out = capsys.readouterr().out
    assert "1000 stars" in out and "20000 files" in out and "39.2 GB" in out
    assert cli.main(["hunt", "select", "--min-sectors", "5", "--max-tmag", "11", "--limit", "7", "--seed", "3"]) == 0
    assert seen[-1][2] == dict(min_sectors=5, max_tmag=11.0, limit=7, seed=3)
    assert cli.main(["hunt", "run", "--run-id", "h"]) == 0
    assert seen[-1] == ("run", (), dict(run_id="h", new=False))
    assert str(config.DATA_DIR / "runs" / "h") in capsys.readouterr().out
    assert cli.main(["hunt", "run"]) == 0 and seen[-1] == ("run", (), dict(run_id=None, new=False))
    assert cli.main(["hunt", "run", "--new"]) == 0 and seen[-1] == ("run", (), dict(run_id=None, new=True))
    with pytest.raises(SystemExit) as e:
        cli.main(["hunt", "run", "--new", "--run-id", "h"])
    assert e.value.code == 2
