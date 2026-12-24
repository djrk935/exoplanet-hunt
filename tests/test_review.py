"""Review page, decision server and evidence report on one synthetic star (Task 11 rulings, section 10). The star is
built once per module; each test works on its own copy of the run directory."""
import http.client
import json
import re
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from exoplanets import config, prepare
from exoplanets.checks import CheckResult, NAMES, read_checks, write_checks
from exoplanets.fit import fit_mid_time, fit_transit, transit_model
from exoplanets.novelty import read_labels, write_labels
from exoplanets.review.build import build_review, ephemeris, groups
from exoplanets.review.dossier import write_dossier
from exoplanets.review.server import make_server
from exoplanets.search import Candidate, Event, read_candidates, write_candidates
from synth import box, make_time, noisy_flux, write_sector_fits

TIC = 4242
START = 1000.0
PNG = b"\x89PNG\r\n\x1a\n"
HEADER = Path(__file__).parents[1].joinpath("src/exoplanets/review/exofop_header.txt").read_text().strip()


def ev(t0, sector=1, depth=0.004):
    return Event(TIC, t0, 0.15, depth, 12.0, 12.0, 1.0, sector, 70, 1.0, float("inf"))


def results(flag_at=None, none_at=None):
    out = []
    for i, name in enumerate(NAMES):
        status = "flag" if name == flag_at else "pass"
        out.append(CheckResult(name, status, None if name == none_at else 0.5 + i, f"threshold of {name}",
                               "a note for the flag" if status == "flag" else ""))
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("review")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "DATA_DIR", root / "data")
    t = make_time(START, days=13)
    model = np.ones(t.size)
    per = [1001.0 + 2.3 * k for k in range(6)]
    for c in per + [1002.15, 1009.05, 1004.45]:
        model *= box(t, c, 0.15, 0.004)
    flux = noisy_flux(t, rel_noise=3e-4) * model
    fits_path = write_sector_fits(root / "raw" / "s1.fits", 1, t, flux, pdcsap_err=np.full(t.size, 1.5))
    prepare.prepare_star(TIC, [fits_path])
    run = root / "run"
    run.mkdir()
    cands = [
        Candidate(f"{TIC}-periodic", TIC, "periodic", [ev(x) for x in per], 2.3, [], per[0], 0.15, 0.004, 20.0, 12.0),
        Candidate(f"{TIC}-duo", TIC, "duo", [ev(1002.15), ev(1009.05)], 6.9, [6.9, 3.45], 1002.15, 0.15, 0.004, 15.0,
                  None),
        Candidate(f"{TIC}-mono", TIC, "mono", [ev(1004.45)], None, [], 1004.45, 0.15, 0.004, 11.0, None),
    ]
    write_candidates(run, cands)
    write_checks(run, {cands[0].id: results(flag_at="shape"), cands[1].id: results(none_at="size"),
                       cands[2].id: results()})
    match = dict(tic=TIC, source="toi", name="<b>x</b>", period_d=2.3, epoch_bjd=2458001.0, duration_h=3.6,
                 depth_ppm=4000.0, disposition="PC", kind="known", label="KNOWN-CANDIDATE", m=1, events=[0, 1])
    write_labels(run, {cands[0].id: ("KNOWN-CANDIDATE", [match]), cands[1].id: ("NEW", []), cands[2].id: ("NEW", [])})
    (run / "run.json").write_text(json.dumps({"catalog_day": "2026-12-22"}))
    (run / "stellar.jsonl").write_text(json.dumps(dict(tic=TIC, rad=None, mass=1.0, rho=1.4, teff=5700.0, tmag=10.5,
                                                       contratio=0.01, lumclass="DWARF")) + "\n")
    yield run
    mp.undo()


@pytest.fixture
def tmp_run(built, tmp_path):
    dest = tmp_path / "run"
    shutil.copytree(built, dest)
    return dest


@pytest.fixture
def server(tmp_run):
    srv = make_server(tmp_run, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def request(srv, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, data


def post(srv, payload, **kw):
    h = {"Content-Type": "application/json"} | kw.pop("headers", {})
    return request(srv, "POST", "/decision", json.dumps(payload), h)


def test_decision_roundtrip(server, tmp_run):
    cid = f"{TIC}-mono"
    assert post(server, dict(id=cid, verdict="keep"))[0] == 200
    status, body = post(server, dict(id=cid, verdict="reject", note="an eclipse"))
    assert status == 200 and json.loads(body)["verdict"] == "reject"
    saved = json.loads((tmp_run / "decisions.json").read_text())
    assert list(saved) == [cid] and saved[cid]["verdict"] == "reject" and saved[cid]["note"] == "an eclipse"
    status, body = request(server, "GET", "/decisions.json")
    assert status == 200 and json.loads(body) == saved


def test_server_localhost_only(tmp_run):
    srv = make_server(tmp_run, port=0)
    try:
        assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.server_close()


def test_decision_rejects_bad_requests(server, tmp_run):
    cid = f"{TIC}-mono"
    assert post(server, dict(id=cid, verdict="keep"), headers={"Content-Type": "text/plain"})[0] == 415
    assert post(server, dict(id=cid, verdict="keep"), headers={"Host": "evil.example"})[0] == 403
    assert post(server, dict(id=cid, verdict="maybe"))[0] == 400
    assert post(server, dict(id="nope", verdict="keep"))[0] == 400
    assert not (tmp_run / "decisions.json").exists()


def test_pages_built(tmp_run):
    index = build_review(tmp_run)
    text = index.read_text()
    assert index == tmp_run / "review" / "index.html" and "2026-12-22" in text
    for cid in (f"{TIC}-periodic", f"{TIC}-duo", f"{TIC}-mono"):
        assert f'href="{cid}.html"' in text
        page = (tmp_run / "review" / f"{cid}.html").read_text()
        pngs = re.findall(r'src="([^"]+\.png)"', page)
        assert len(pngs) >= 5
        for p in pngs:
            assert (tmp_run / "review" / p).read_bytes().startswith(PNG)
    page = (tmp_run / "review" / f"{TIC}-periodic.html").read_text()
    assert "&lt;b&gt;x&lt;/b&gt;" in page and "<b>x</b>" not in page


def test_exofop_row_shape(tmp_run):
    for cid in (f"{TIC}-periodic", f"{TIC}-duo", f"{TIC}-mono"):
        report = write_dossier(tmp_run, cid)
        folder = report.parent
        header, row = (folder / "exofop_row.txt").read_text().splitlines()
        assert header == HEADER
        names, values = header.split("|"), row.split("|")
        assert len(values) == len(names) == 46
        f = dict(zip(names, values))
        assert len(f["notes"]) <= 120 and float(f["epoch"]) > 2457000
        assert f["flag"] == "newctoi" and f["disp"] == "PC"
        text = report.read_text()
        for word in ("refereed", "Planet Hunters TESS", "TSTPC", "exofop-support@ipac.caltech.edu"):
            assert word in text
        for png in ("lc", "events", "fold", "sap", "centroid", "secondary"):
            assert (folder / f"{png}.png").read_bytes().startswith(PNG)


def test_mid_time_recovers_injected():
    t = 1000 + np.arange(-0.5, 0.5, 2 / 1440)
    truth = 1000 + 3 / 1440
    f = transit_model(t, 0.1, 0.3, truth, 0.15) + 3e-4 * np.random.default_rng(1).standard_normal(t.size)
    err = np.full(t.size, 3e-4)
    r = fit_mid_time(t, f, err, 1000.0, 0.1, 0.3, 0.15)
    assert r["ok"] and not r["at_bound"]
    assert abs(r["tc"] - truth) < 3 * r["tc_err"] and r["tc_err"] < 2 / 1440
    fit = fit_transit(t, f, err, 1000.0, 0.15)
    unit = transit_model([fit["t0"]], fit["k"], fit["b"], fit["t0"], fit["duration"])[0]
    assert abs(fit["depth"] - (1 - unit)) < 1e-12


def test_ephemeris_from_times():
    n = np.array([0, 1, 2, 5, 9])
    times = 2000 + 3.7 * n + 1e-3 * np.random.default_rng(3).standard_normal(5)
    epoch, e_err, period, p_err = ephemeris(times, np.full(5, 1e-3), 3.7)
    assert abs(period - 3.7) < 3 * p_err and abs(epoch - (2000 + 3 * 3.7)) < 3 * e_err
    assert all(np.isfinite(ephemeris(times[:2], np.full(2, 1e-3), 3.7)))
    assert ephemeris(times[:1], np.full(1, 1e-3), 3.7) is None


def test_shared_event_groups():
    def c(cid, tic, kind, times, period=None):
        evs = [Event(tic, x, 0.15, 0.004, 9.0, 9.0, 1.0, 1, 70, 1.0, 1.0) for x in times]
        return Candidate(cid, tic, kind, evs, period, [], times[0], 0.15, 0.004, 9.0, None)

    cands = [c("per", 1, "periodic", [10.0, 20.0, 30.0], 10.0), c("duo", 1, "duo", [20.001, 45.0]),
             c("mono", 1, "mono", [60.0]), c("other", 2, "mono", [20.0])]
    assert sorted(map(sorted, groups(cands))) == [["duo", "per"], ["mono"], ["other"]]


def test_decision_rejects_unhashable_id_and_odd_length(server, tmp_run):
    assert post(server, dict(id=[1], verdict="keep"))[0] == 400
    assert post(server, dict(id={"a": 1}, verdict="keep"))[0] == 400
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    conn.putrequest("POST", "/decision")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", "\u00b2")
    conn.endheaders()
    assert conn.getresponse().status == 411
    conn.close()
    assert not (tmp_run / "decisions.json").exists()


def test_dossier_analyses_only_its_candidate(tmp_run, monkeypatch):
    from exoplanets.review import build
    seen = []
    real = build.analyse
    monkeypatch.setattr(build, "analyse", lambda star, cand: seen.append(cand.id) or real(star, cand))
    with pytest.raises(ValueError, match="unknown candidate id"):
        write_dossier(tmp_run, "nope")
    assert seen == []
    write_dossier(tmp_run, f"{TIC}-mono")
    assert seen == [f"{TIC}-mono"]


def relabel(run, mono_rows):
    write_labels(run, {f"{TIC}-periodic": read_labels(run)[f"{TIC}-periodic"], f"{TIC}-duo": ("NEW", []),
                       f"{TIC}-mono": ("NEW", mono_rows)})


ROW = dict(tic=TIC, source="toi", period_d=1.5, epoch_bjd=2458000.2, duration_h=2.0, depth_ppm=900.0, kind="known",
           m=[], events=[], offset_sigma=None, too_uncertain=False, overlaps=[])


def test_novelty_lists_every_row_with_offsets_and_warns_on_overlaps(tmp_run):
    rows = [ROW | dict(name="TOI-9.01", disposition="KP", label="KNOWN-PLANET", offset_h=-1.25, offset_sigma=-40.0,
                       overlaps=[0]),
            ROW | dict(name="TOI-10.01", disposition="PC", label="KNOWN-CANDIDATE", offset_h=30.0, offset_sigma=2.0,
                       too_uncertain=True),
            ROW | dict(name="TOI-11.01", disposition="PC", label="KNOWN-CANDIDATE", offset_h=0.1, m=[1, 0.5],
                       events=[0])]
    relabel(tmp_run, rows)
    index = build_review(tmp_run).read_text(encoding="utf-8")
    assert "NEW; overlaps the predicted transit of TOI-9.01" in index
    page = (tmp_run / "review" / f"{TIC}-mono.html").read_text(encoding="utf-8")
    report = write_dossier(tmp_run, f"{TIC}-mono").read_text(encoding="utf-8")
    for text in (page, report):
        assert "Offset (h)" in text and "-1.25" in text and "-40.0" in text and "+30.00" in text
        assert "the matched event farthest from it, or the event nearest to it when the row matches none" in text
        assert "ephemeris too uncertain" in text and "1, 0.5" in text
        assert "Overlaps the predicted transit of TOI-9.01 (KNOWN-PLANET), event 1" in text
    duo = (tmp_run / "review" / f"{TIC}-duo.html").read_text(encoding="utf-8")  # its star has no catalog row
    assert "No catalog row for this star." in duo
    assert "No catalog row for this star." in write_dossier(tmp_run, f"{TIC}-duo").read_text(encoding="utf-8")
    periodic = (tmp_run / "review" / f"{TIC}-periodic.html").read_text(encoding="utf-8")
    assert "<td>1</td><td>1, 2</td><td>n/a</td>" in periodic  # a row written before the offsets: one m, no offset


def test_one_failing_candidate_does_not_stop_the_review(tmp_run, monkeypatch, capsys):
    from exoplanets.review import build, plots
    real_analyse, real_draw = build.analyse, plots.draw_all

    def analyse(star, cand):
        if cand.kind == "duo":
            raise FloatingPointError("broken duo")
        return real_analyse(star, cand)

    def draw_all(star, cand, *a, **k):
        if cand.kind == "mono":
            raise RuntimeError("broken plot")
        return real_draw(star, cand, *a, **k)

    monkeypatch.setattr(build, "analyse", analyse)
    monkeypatch.setattr(plots, "draw_all", draw_all)
    index = build_review(tmp_run).read_text(encoding="utf-8")
    assert f"{TIC}-duo.html\">{TIC}-duo</a> (page error)" in index and f"{TIC}-mono</a> (page error)" in index
    assert f"{TIC}-periodic</a> (page error)" not in index
    duo = (tmp_run / "review" / f"{TIC}-duo.html").read_text(encoding="utf-8")
    assert "FloatingPointError: broken duo" in duo and 'id="decision"' in duo
    assert "RuntimeError: broken plot" in (tmp_run / "review" / f"{TIC}-mono.html").read_text(encoding="utf-8")
    assert "broken duo" in capsys.readouterr().err
    with pytest.raises(ValueError, match="broken duo"):
        write_dossier(tmp_run, f"{TIC}-duo")


def test_review_loads_each_star_once(tmp_run, monkeypatch):
    from exoplanets.review import build
    calls, real = [], prepare.load_star
    monkeypatch.setattr(build.prepare, "load_star", lambda tic: calls.append(tic) or real(tic))
    assert len(build.load_run(tmp_run)) == 3 and calls == [TIC]


def test_skipped_checks_and_sectors_are_shown(tmp_run):
    from dataclasses import replace
    from exoplanets.review import build
    res = read_checks(tmp_run)
    res[f"{TIC}-mono"] = [replace(r, status="skip") if r.name in ("size", "density") else r
                          for r in res[f"{TIC}-mono"]]
    write_checks(tmp_run, res)
    index = build_review(tmp_run).read_text(encoding="utf-8")
    assert "<td>pass, 2 skipped</td>" in index
    assert "pass, 2 skipped" in (tmp_run / "review" / f"{TIC}-mono.html").read_text(encoding="utf-8")
    assert "| Checks verdict | pass, 2 skipped |" in write_dossier(tmp_run, f"{TIC}-mono").read_text(encoding="utf-8")
    item = build.load_run(tmp_run, only=f"{TIC}-mono")[0]
    item.star.meta.update(skipped_sectors=[50, 52], skip_reasons={50: "median good PDCSAP <= 0"})
    assert ("Skipped sectors", "50 (median good PDCSAP <= 0), 52") in build.identity(item)


def test_hunt_review_shows_peers_that_are_not_reviewed(tmp_run):
    from dataclasses import replace
    cands = read_candidates(tmp_run)
    extra = replace(cands[2], id=f"{TIC}-mono-2", events=[ev(1002.15)], t0=1002.15)  # shares the duo's first event
    write_candidates(tmp_run, cands + [extra])
    res = read_checks(tmp_run)
    write_checks(tmp_run, res | {extra.id: results()})
    write_labels(tmp_run, read_labels(tmp_run) | {extra.id: ("KNOWN-PLANET", [])})
    (tmp_run / "run.json").write_text(json.dumps({"catalog_day": "2026-12-22", "set_name": "hunt"}))
    build_review(tmp_run)
    page = (tmp_run / "review" / f"{TIC}-duo.html").read_text(encoding="utf-8")
    assert f"{TIC}-mono-2 (not reviewed)" in page and f'href="{TIC}-mono-2.html"' not in page


def test_dossier_tables_escape_html():
    from exoplanets.review.dossier import md_table
    assert md_table(["a"], [["<b>x</b> | y"]]).splitlines()[-1] == "| &lt;b&gt;x&lt;/b&gt; \\| y |"


def test_corrupt_decisions_file_gets_a_json_error_and_is_kept(server, tmp_run):
    (tmp_run / "decisions.json").write_text("{not json")
    status, body = post(server, dict(id=f"{TIC}-mono", verdict="keep"))
    assert status == 500 and "decisions.json" in json.loads(body)["error"]
    assert (tmp_run / "decisions.json").read_text() == "{not json"
