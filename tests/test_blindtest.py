"""Blind-test harness: sample, blind run, matching rules and score (Task 12A rulings). No network."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from exoplanets import blindtest, catalogs, config, fetch, fit, prepare, search
from exoplanets.checks import CheckResult, write_checks
from exoplanets.search import Candidate, Event, write_candidates
from synth import box, make_time, noisy_flux, write_sector_fits

DAY = "2026-12-22"
TOI700 = 150428135
OFF = 2457000.0
NAN = float("nan")


def write_catalogs(root, toi, ctoi=(), arc=()):
    """toi rows: (tic, disposition); ctoi rows: tic; arc rows: tic. Columns as load_known reads them."""
    d = root / "catalogs" / DAY
    d.mkdir(parents=True)
    pd.DataFrame([{"TIC ID": t, "Planet Name": None, "TOI": 100 + i + 0.01, "Period (days)": 3.0 + i,
                   "Epoch (BJD)": OFF + 1000 + i, "Duration (hours)": 3.0, "Depth (ppm)": 1000.0,
                   "TFOPWG Disposition": disp} for i, (t, disp) in enumerate(toi)],
                 columns=["TIC ID", "Planet Name", "TOI", "Period (days)", "Epoch (BJD)", "Duration (hours)",
                          "Depth (ppm)", "TFOPWG Disposition", "Period (days) err", "Epoch (BJD) err"]
                 ).to_csv(d / "toi.csv", index=False)
    pd.DataFrame([{"TIC ID": t, "CTOI": 5 + i, "TFOPWG Disposition": None, "User Disposition": None,
                   "Period (days)": 2.0, "Transit Epoch (BJD)": OFF + 1000, "Duration (hrs)": 2.0, "Depth ppm": 500.0}
                  for i, t in enumerate(ctoi)],
                 columns=["TIC ID", "CTOI", "TFOPWG Disposition", "User Disposition", "Period (days)",
                          "Transit Epoch (BJD)", "Duration (hrs)", "Depth ppm", "Period (days) Error",
                          "Transit Epoch (BJD) err"]).to_csv(d / "ctoi.csv", index=False)
    pd.DataFrame([{"tic_id": f"TIC {t}", "pl_name": f"P {t}", "pl_orbper": 5.0, "pl_tranmid": OFF + 1000,
                   "pl_trandur": 2.0, "pl_trandep": 0.1} for t in arc],
                 columns=["tic_id", "pl_name", "pl_orbper", "pl_tranmid", "pl_trandur", "pl_trandep", "pl_orbpererr1",
                          "pl_tranmiderr1"]).to_csv(d / "pscomppars.csv", index=False)


def write_manifest(root, sectors_by_tic):
    rows = [(t, s, f"tess{t}-s{s:04d}_lc.fits") for t, ss in sectors_by_tic.items() for s in ss]
    d = root / "manifest"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["tic", "sector", "filename"]).astype({"tic": np.int64, "sector": np.int16}
                                                                     ).to_parquet(d / "files.parquet", index=False)


def tmag_of(tics):
    return pd.DataFrame({"tic": np.array(list(tics), dtype=np.int64), "tmag": [8 + (int(t) % 100) / 10 for t in tics]}
                        ).reindex(columns=catalogs.TIC_COLS)


def read_all(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted((root / "blindtest").rglob("*")) if p.is_file()}


def test_sets_disjoint_and_seeded(tmp_data, monkeypatch):
    hosts = [(1000 + i, "CP" if i % 2 else "KP") for i in range(12)]
    fps = [(2000 + i, "FP") for i in range(8)]
    fas = [(3000 + i, "FA") for i in range(8)]
    mixed = [(4000, "FP"), (4000, "PC"), (4001, "CP")]  # no category: mixed dispositions, a host with one sector
    toi = hosts + fps + fas + mixed + [(TOI700, "CP")]
    write_catalogs(tmp_data, toi, ctoi=[5000, 5001], arc=[5002])
    nulls = list(range(6000, 6060))
    sectors = {t: [1, 5, 9] for t, _ in hosts} | {t: [2, 3] for t, _ in fps + fas} | {t: [1] for t in nulls}
    sectors |= {4000: [1], 4001: [1], TOI700: [1, 2, 3], 5000: [1], 5001: [1], 5002: [1]}
    write_manifest(tmp_data, sectors)
    monkeypatch.setattr(catalogs, "fetch_tic_params", lambda tics: tmag_of(tics))
    kw = dict(n_hosts=3, n_null=5, n_fp=3, n_fa=3, max_sectors=2)

    blindtest.build_sample(DAY, **kw)
    first = read_all(tmp_data)
    blindtest.build_sample(DAY, **kw)
    assert read_all(tmp_data) == first
    root = tmp_data / "blindtest"
    assert json.loads((root / "sample.json").read_text())["counts"]["calib"] == {
        "host": 3, "fp": 3, "fa": 3, "null": 5}

    tic_sets, cats = {}, {}
    for s in ("calib", "test"):
        tg = pd.read_csv(root / s / "targets.csv")
        lab = pd.read_csv(root / "labels" / f"{s}.csv", keep_default_na=False, na_values=[""])
        assert list(tg.columns) == ["tic", "sectors"] and list(tg.tic) == sorted(tg.tic)
        assert list(lab.columns) == ["tic", "category", "name", "period_d", "epoch_bjd", "duration_h", "depth_ppm",
                                     "disposition"]
        assert all(len(x.split()) <= 2 for x in tg.sectors)
        tic_sets[s] = set(tg.tic)
        cats[s] = lab.groupby("tic").category.first().to_dict()
        assert set(lab.tic) == tic_sets[s]
    assert tic_sets["calib"].isdisjoint(tic_sets["test"])
    assert not any(TOI700 in t for t in tic_sets.values())
    assert not any(t in (4000, 4001, 5000, 5001, 5002) for ts in tic_sets.values() for t in ts)
    for s, c in cats.items():
        assert {t: v for t, v in c.items() if v != "null"} == {
            t: ("host" if t < 2000 else "fp" if t < 3000 else "fa") for t, v in c.items() if v != "null"}
        assert all(t >= 6000 for t, v in c.items() if v == "null")
    host_rows = pd.read_csv(root / "labels" / "calib.csv").query("category == 'host'")
    assert set(host_rows.disposition) <= {"CP", "KP"} and len(host_rows) == 3
    # fewer eligible than 2n: calib gets ceil(len/2), test the rest, and it warns
    with pytest.warns(UserWarning, match="fp"):
        blindtest.build_sample(DAY, **{**kw, "n_fp": 5})
    counts = json.loads((root / "sample.json").read_text())["counts"]
    assert counts["calib"]["fp"] == 4 and counts["test"]["fp"] == 4


def test_missing_manifest(tmp_data):
    write_catalogs(tmp_data, [(1, "CP")])
    with pytest.raises(FileNotFoundError, match="manifest"):
        blindtest.build_sample(DAY)


def fits_for(tic, t, flux):
    name = f"tess{tic}-s0001_lc.fits"
    return write_sector_fits(fetch.local_path(fetch.s3_url(tic, 1, name)), 1, t, flux,
                             pdcsap_err=np.full(t.size, 1.5))


def setup_run(tmp_data, monkeypatch, stars, labels=True):
    """stars: tic -> flux builder or None for a corrupt file. Writes catalogs, manifest, targets and a labels dir."""
    write_catalogs(tmp_data, [(7, "PC")])
    write_manifest(tmp_data, {t: [1] for t in stars})
    monkeypatch.setattr(fetch, "download", lambda urls, *a, **k: None)
    monkeypatch.setattr(catalogs, "fetch_tic_params", lambda tics: tmag_of(tics[:1]).assign(rad=1.0, mass=1.0))
    monkeypatch.setattr(catalogs, "fetch_tces", lambda day: pd.DataFrame(
        columns=["tic", "period_d", "epoch_bjd", "duration_h", "source_file"]))
    for tic, build in stars.items():
        if build is None:
            p = fetch.local_path(fetch.s3_url(tic, 1, f"tess{tic}-s0001_lc.fits"))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"not a fits file")
        else:
            t = make_time(1000.0, days=9)
            fits_for(tic, t, build(t))
    d = tmp_data / "blindtest"
    (d / "calib").mkdir(parents=True)
    pd.DataFrame({"tic": list(stars), "sectors": ["1"] * len(stars)}).to_csv(d / "calib" / "targets.csv", index=False)
    (d / "sample.json").write_text(json.dumps({"day": DAY, "seed": 1, "max_sectors": 6, "counts": {}}))
    (d / "labels").mkdir()
    (d / "labels" / "calib.csv").write_text("tic,category\n111,null\n")


def planet_flux(t):
    model = np.ones(t.size)
    for k in range(4):
        model *= box(t, 1001.0 + 2.3 * k, 0.15, 0.004)
    return noisy_flux(t, rel_noise=3e-4) * model


RUN_FILES = ["run.json", "stellar.jsonl", "candidates.jsonl", "checks.jsonl", "novelty.jsonl", "timing.csv",
             "inverted/candidates.jsonl", "inverted/checks.jsonl"]


def test_run_cannot_see_labels(tmp_data, monkeypatch):
    setup_run(tmp_data, monkeypatch, {111: planet_flux, 222: lambda t: noisy_flux(t, seed=3)})
    labels = tmp_data / "blindtest" / "labels"
    labels.chmod(0)
    try:
        run_dir = blindtest.run("calib", "r1")
    finally:
        labels.chmod(0o755)
    assert run_dir == tmp_data / "runs" / "r1"
    for f in RUN_FILES:
        assert (run_dir / f).exists(), f
    assert not (run_dir / "errors.jsonl").exists()
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["catalog_day"] == DAY and meta["set_name"] == "calib" and meta["n_stars"] == 2 and meta["invert"]
    stellar = [json.loads(x) for x in (run_dir / "stellar.jsonl").read_text().splitlines()]
    assert [r["tic"] for r in stellar] == [111, 222]
    assert stellar[0]["rad"] == 1.0 and stellar[0]["teff"] is None  # NaN becomes null
    assert list(pd.read_csv(run_dir / "timing.csv").columns) == [
        "tic", "prepare_s", "search_s", "checks_s", "novelty_s", "invert_s", "total_s"]
    assert any(c.tic == 111 for c in search.read_candidates(run_dir))
    with pytest.raises(FileExistsError):
        blindtest.run("calib", "r1")


def test_star_error_recorded_and_run_continues(tmp_data, monkeypatch, capsys):
    setup_run(tmp_data, monkeypatch, {222: lambda t: noisy_flux(t, seed=3), 333: None})
    targets = pd.DataFrame({"tic": [333, 222], "sectors": [[1], [1]]})
    run_dir = blindtest.run_targets(targets, "r2", DAY, invert=False)
    err = [json.loads(x) for x in (run_dir / "errors.jsonl").read_text().splitlines()]
    assert len(err) == 1 and err[0]["tic"] == 333 and err[0]["stage"] == "prepare" and ":" in err[0]["error"]
    assert "333" in capsys.readouterr().out
    assert list(pd.read_csv(run_dir / "timing.csv").tic) == [222]
    assert not (run_dir / "inverted").exists()
    assert json.loads((run_dir / "run.json").read_text())["invert"] is False


def test_run_tics(tmp_data, monkeypatch):
    setup_run(tmp_data, monkeypatch, {222: lambda t: noisy_flux(t, seed=3)})
    run = blindtest.run_tics([222], day=DAY, invert=False)
    assert run.parent == tmp_data / "runs" and run.name.startswith("adhoc-")
    assert json.loads((run / "run.json").read_text())["set_name"] == "adhoc"
    assert blindtest.run_tics([222], run_id="r3", invert=False).name == "r3"  # day from the newest catalogs directory
    with pytest.raises(ValueError, match="999"):
        blindtest.run_tics([999], run_id="r4", day=DAY)


def test_period_match_rules():
    assert blindtest.matches(P=7.0, true=3.5) and blindtest.matches(P=3.5, true=7.0)
    assert not blindtest.matches(P=5.0, true=3.5)
    assert blindtest.matches(P=3.51, true=3.5) and not blindtest.matches(P=3.6, true=3.5)


def test_single_match_rule():
    T = 0.2
    times = np.array([10.0, 20.0])
    assert blindtest.single_match(20.0 + 0.49 * T, times, T)
    assert not blindtest.single_match(20.0 + 0.6 * T, times, T)
    assert not blindtest.single_match(10.0, np.array([]), T)
    # a candidate at half the true period: t0 sits half a true period off a true transit, t0 + P is on one
    assert blindtest.epoch_match(t0=10.0 + 2.0, P=2.0, epoch=10.0, P_true=4.0, T14=T) is True
    assert not blindtest.epoch_match(t0=10.0 + 1.0, P=2.0, epoch=10.0, P_true=4.0, T14=T)
    assert blindtest.epoch_match(t0=10.0 + 8 * 4.0 + 0.05, P=4.0, epoch=10.0, P_true=4.0, T14=T)


def test_true_times_needs_coverage():
    t = make_time(1000.0, days=10)
    star = SimpleNamespace(time=t, good=(t < 1004.0) | (t > 1004.5))  # cadences missing around 1004.2
    out = blindtest.true_times(star, 1001.0, 1.6, 0.2)
    assert np.allclose(out, [1001.0, 1002.6, 1005.8, 1007.4, 1009.0])  # 1004.2 has no good cadences; none before data
    assert list(blindtest.true_times(star, 1003.0, None, 0.2)) == [1003.0]
    assert blindtest.true_times(star, 1500.0, None, 0.2).size == 0
    assert blindtest.true_times(star, NAN, 2.0, 0.2).size == 0


def test_expected_snr_box():
    t = make_time(1000.0, days=13)
    depth, T14, sigma_white = 0.002, 0.15, 3e-4
    model = np.ones(t.size)
    times = np.array([1003.0, 1006.0, 1009.0])
    for c in times:
        model *= box(t, c, T14, depth)
    path = write_sector_fits(config.DATA_DIR / "raw" / "s.fits", 1, t, noisy_flux(t, rel_noise=sigma_white) * model,
                             pdcsap_err=np.full(t.size, 1.5))
    prepare.prepare_star(5, [path])
    star = prepare.load_star(5)
    want = depth / (sigma_white / np.sqrt(T14 / search.CADENCE_D)) * np.sqrt(times.size)
    got = blindtest.expected_snr(star, depth, T14, times)
    assert abs(got - want) < 0.3 * want
    assert np.isnan(blindtest.expected_snr(star, depth, T14, np.array([])))


def test_invert_and_pick_sectors():
    flat = {w: np.array([0.99, 1.01, np.nan]) for w in config.WINDOWS_D}
    star = SimpleNamespace(tic=1, flux=np.array([0.98, 1.02, 1.0]), flat=flat, time=np.arange(3.0))
    # replace() needs a dataclass, so use a real Star
    star = prepare.Star(tic=1, time=np.arange(3.0), flux=star.flux, flux_err=np.ones(3), sector=np.ones(3, np.int16),
                        quality=np.zeros(3, np.int32), good=np.ones(3, bool), sap=np.ones(3), sap_bkg=np.ones(3),
                        mom_centr1=np.ones(3), mom_centr2=np.ones(3), flat=flat,
                        flat_err={w: np.ones(3) for w in flat}, meta={"sectors": [1]})
    inv = blindtest.invert(star)
    np.testing.assert_allclose(inv.flux, [1.02, 0.98, 1.0])
    for w in flat:
        np.testing.assert_allclose(inv.flat[w], [1.01, 0.99, np.nan])
    assert inv.time is star.time and inv.meta is star.meta and star.flux[0] == 0.98
    assert blindtest.pick_sectors(list(range(1, 14)), 6) == [1, 3, 6, 8, 11, 13]
    assert blindtest.pick_sectors([3, 9], 6) == [3, 9]


def stars_file(run, tics):
    (run / "stellar.jsonl").write_text("".join(json.dumps({"tic": t}) + "\n" for t in tics))


def test_score_counts(tmp_data, monkeypatch):
    stub = SimpleNamespace(time=1000.0 + np.arange(0, 100, 2 / 1440), good=np.ones(100 * 720, bool))
    monkeypatch.setattr(prepare, "load_star", lambda tic: stub)
    monkeypatch.setattr(blindtest, "expected_snr", lambda *a, **k: 20.0)
    d = tmp_data / "blindtest" / "labels"
    d.mkdir(parents=True)
    row = lambda tic, cat, name="", P=NAN, e=NAN, disp="": dict(
        tic=tic, category=cat, name=name, period_d=P, epoch_bjd=e, duration_h=3.0, depth_ppm=1000.0, disposition=disp)
    pd.DataFrame([row(1, "host", "A", 5.0, OFF + 1001.0, "CP"), row(1, "host", "B", 11.0, OFF + 1003.5, "KP"),
                  row(1, "host", "C", 7.0, OFF + 1002.0, "PC"),
                  row(2, "fp", "F", 4.0, OFF + 1002.0, "FP"), row(3, "fa", "G", 6.0, OFF + 1003.0, "FA"),
                  row(4, "null")]).to_csv(d / "calib.csv", index=False)

    def ev(tic, t0):
        return Event(tic, t0, 0.125, 0.001, 9.0, 9.0, 1.0, 1, 50, 5.0, 5.0)

    def cand(tic, kind, t0, period=None):
        return Candidate(f"{tic}-{kind}-{t0:.3f}", tic, kind, [ev(tic, t0)], period, [], t0, 0.125, 0.001, 9.0, None)
    c_a = cand(1, "periodic", 1001.0, 5.0)  # recovers A, flagged
    c_f = cand(2, "periodic", 1002.0, 4.0)  # matches the FP row, fails
    c_g = cand(3, "mono", 1003.01)  # matches the FA row, passes
    c_n1, c_n2 = cand(4, "mono", 1010.0), cand(4, "mono", 1020.0)
    c_inv = cand(1, "mono", 1030.0)
    verdict = {c_a.id: "flag", c_f.id: "fail", c_g.id: "pass", c_n1.id: "flag", c_n2.id: "fail", c_inv.id: "pass"}
    mk = lambda v: [CheckResult("shape", v, None, "", "")]
    run = tmp_data / "runs" / "r1"
    write_candidates(run, [c_a, c_f, c_g, c_n1, c_n2])
    write_checks(run, {c.id: mk(verdict[c.id]) for c in (c_a, c_f, c_g, c_n1, c_n2)})
    write_candidates(run / "inverted", [c_inv])
    write_checks(run / "inverted", {c_inv.id: mk("pass")})
    (run / "run.json").write_text(json.dumps({"catalog_day": DAY, "invert": True, "set_name": "calib"}))
    stars_file(run, [1, 2, 3, 4])
    pd.DataFrame({"tic": [1, 2, 3, 4], "prepare_s": 1.0, "search_s": 2.0, "checks_s": 3.0, "novelty_s": 0.1,
                  "invert_s": 4.0, "total_s": [10.0, 11.0, 12.0, 13.0]}).to_csv(run / "timing.csv", index=False)

    r = blindtest.score("calib", "r1")
    assert r["n_planets"] == 2 and r["recovery_all"] == 0.5 and r["found_all"] == 0.5
    assert r["n_planets_snr15"] == 2 and r["recovery_snr15"] == 0.5
    assert r["fp_rejection"] == 1.0 and r["n_fp_detected"] == 1 and r["n_fp_undetected"] == 0
    assert r["fa_rejection"] == 0.0 and r["n_fa_detected"] == 1
    assert r["false_alarms_per_null_star"] == 1.0 and r["false_alarms_per_inverted_star"] == 0.25
    assert r["runtime_median_s"] == 11.5 and r["n_errors"] == 0
    text = (run / "report.md").read_text()
    assert "r1" in text and DAY in text and "met" in text and "missed" in text
    assert set(r) >= {"recovery_all", "recovery_snr15", "found_all", "found_snr15", "n_planets", "n_planets_snr15",
                      "fp_rejection", "fa_rejection", "n_fp_detected", "n_fa_detected", "n_fp_undetected",
                      "n_fa_undetected", "false_alarms_per_null_star", "false_alarms_per_inverted_star",
                      "runtime_median_s", "runtime_p90_s", "n_errors"}


def test_score_errors_and_no_inversion(tmp_data, monkeypatch):
    monkeypatch.setattr(prepare, "load_star", lambda tic: SimpleNamespace(
        time=1000.0 + np.arange(0, 100, 2 / 1440), good=np.ones(100 * 720, bool)))
    monkeypatch.setattr(blindtest, "expected_snr", lambda *a, **k: NAN)
    d = tmp_data / "blindtest" / "labels"
    d.mkdir(parents=True)
    pd.DataFrame([dict(tic=1, category="host", name="A", period_d=5.0, epoch_bjd=OFF + 1001.0, duration_h=3.0,
                       depth_ppm=1000.0, disposition="CP"), dict(tic=4, category="null")]
                 ).to_csv(d / "calib.csv", index=False)
    run = tmp_data / "runs" / "r1"
    write_candidates(run, [])
    write_checks(run, {})
    (run / "run.json").write_text(json.dumps({"catalog_day": DAY, "invert": False, "set_name": "calib"}))
    stars_file(run, [1, 4])
    (run / "errors.jsonl").write_text(json.dumps({"tic": 1, "stage": "search", "error": "ValueError: x"}) + "\n"
                                      + json.dumps({"tic": 4, "stage": "prepare", "error": "ValueError: y"}) + "\n")
    pd.DataFrame(columns=["tic", "prepare_s", "search_s", "checks_s", "novelty_s", "invert_s", "total_s"]
                 ).to_csv(run / "timing.csv", index=False)
    r = blindtest.score("calib", "r1")
    assert r["n_errors"] == 2 and r["found_all"] == 0.0 and r["recovery_snr15"] is None
    assert r["false_alarms_per_null_star"] is None and r["false_alarms_per_inverted_star"] is None
    assert r["fp_rejection"] is None and r["runtime_median_s"] is None
    assert "ValueError: y" in (run / "report.md").read_text()


def test_null_tmag_matching_and_borrowing():
    host = np.arange(10.0, 20.0)  # ten decile bins
    tmag = {t: 10.0 + t / 10 for t in range(100)}  # pool Tmag 10.0 ... 19.9, one star per 0.1
    got = blindtest._pick_nulls(list(range(100)), tmag, host, 10)
    edges = np.quantile(host, np.arange(1, 10) / 10)
    assert sorted(np.searchsorted(edges, [tmag[t] for t in got], side="right")) == list(range(10))  # one per bin
    # every star sits in the top bin: the other bins borrow from the nearest, lowest bin first on ties
    top = {t: 30.0 for t in range(15)}
    assert len(blindtest._pick_nulls(list(range(15)), top, host, 12)) == 12
    with pytest.warns(UserWarning, match="null"):
        assert len(blindtest._pick_nulls([0, 1], {0: 10.0, 1: 11.0}, host, 5)) == 2


def test_score_refuses_mismatched_run(tmp_data):
    d = tmp_data / "blindtest" / "labels"
    d.mkdir(parents=True)
    pd.DataFrame([dict(tic=t, category="null", disposition=None) for t in range(1, 14)]).to_csv(d / "test.csv", index=False)
    run = tmp_data / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"catalog_day": DAY, "set_name": "calib"}))
    with pytest.raises(ValueError, match="'calib'.*'test'"):
        blindtest.score("test", "r1")
    (run / "run.json").write_text(json.dumps({"catalog_day": DAY, "set_name": "test"}))
    stars_file(run, [1, 2])
    with pytest.raises(ValueError, match=r"11 label TICs.*\[3, 4, 5, 6, 7, 8, 9, 10, 11, 12\]"):
        blindtest.score("test", "r1")


def synth_sector(sector=1, start=1000.0, days=9):
    t = make_time(start, days=days)
    n = t.size
    flux = noisy_flux(t, seed=sector)
    return prepare.SectorData(sector, t, flux, np.full(n, 1.5), flux * 1.01, np.full(n, 100.0), np.full(n, 10.0),
                              np.full(n, 20.0), np.zeros(n, np.int32), 1.0, 1.0)


def test_inject_scales_flux():
    a, b = synth_sector(1), synth_sector(2, start=1030.0)
    before = [(s.pdcsap.copy(), s.sap.copy()) for s in (a, b)]
    p = dict(t0=1003.0, period=30.0, k=0.05, b=0.3, T14=0.2)
    out = blindtest.inject([a, b], p)
    for s, o, (pd0, sap0) in zip((a, b), out, before):
        m = fit.transit_model(s.time, 0.05, 0.3, 1003.0, 0.2, 30.0)
        assert m.min() < 1
        np.testing.assert_array_equal(o.pdcsap, pd0 * m)
        np.testing.assert_array_equal(o.sap, sap0 * m)
        np.testing.assert_array_equal(s.pdcsap, pd0)  # input untouched
        np.testing.assert_array_equal(s.sap, sap0)
        for f in ("sector", "time", "pdcsap_err", "sap_bkg", "mom_centr1", "mom_centr2", "quality", "crowdsap",
                  "flfrcsap"):
            assert getattr(o, f) is getattr(s, f)


def test_draw_injection_recipe(tmp_data):
    path = write_sector_fits(config.DATA_DIR / "raw" / "s.fits", 1, make_time(1000.0, days=27),
                             noisy_flux(make_time(1000.0, days=27)), pdcsap_err=np.full(make_time(1000.0, days=27).size, 1.5))
    prepare.prepare_star(5, [path])
    star = prepare.load_star(5)
    stellar = {"rho": NAN, "mass": 0.8, "rad": 0.9}
    draws = [blindtest.draw_injection(star, stellar, np.random.default_rng(3)) for _ in range(2)]
    assert draws[0] == draws[1]
    rng = np.random.default_rng(4)
    for _ in range(4):
        d = blindtest.draw_injection(star, stellar, rng)
        assert 20 <= d["period"] <= 1000 and 0 <= d["b"] <= 0.9 and d["n_transits"] >= 1
        assert np.isfinite(d["expected_snr"]) and d["expected_snr"] > 0 and 5 <= d["snr_target"] <= 40
        assert d["depth"] == 1 - fit.transit_model([d["t0"]], d["k"], d["b"], d["t0"], d["T14"], d["period"])[0]
        assert set(d) == {"t0", "period", "k", "b", "T14", "depth", "n_transits", "snr_target", "expected_snr"}


def test_draw_injection_skips_orbits_inside_the_star(tmp_data, monkeypatch):
    path = write_sector_fits(config.DATA_DIR / "raw" / "s.fits", 1, make_time(1000.0, days=27),
                             noisy_flux(make_time(1000.0, days=27)), pdcsap_err=np.full(make_time(1000.0, days=27).size, 1.5))
    prepare.prepare_star(5, [path])
    star = prepare.load_star(5)
    stellar = {"rho": NAN, "mass": 1.0, "rad": 60.0}
    # a 27-day star cannot measure the SNR of multi-day transits, so only the orbit geometry is exercised
    monkeypatch.setattr(blindtest, "true_times", lambda star, t0, P, T14: np.array([t0]))
    monkeypatch.setattr(blindtest, "expected_snr", lambda *a: 10.0)
    rng = np.random.default_rng(1)
    for _ in range(50):
        d = blindtest.draw_injection(star, stellar, rng)
        assert d["T14"] < d["period"] / 2
        assert 215.03 * (1 / 60**3) ** (1 / 3) * (d["period"] / 365.25) ** (2 / 3) > 1


def test_inject_run_writes_outputs(tmp_data, monkeypatch):
    setup_run(tmp_data, monkeypatch, {111: lambda t: noisy_flux(t, seed=5)})
    run_dir = blindtest.inject_run(n=2, seed=7, run_id="inj1")
    assert run_dir == tmp_data / "runs" / "inj1"
    inj = pd.read_csv(run_dir / "injections.csv")
    assert list(inj.columns) == [
        "inj_id", "tic", "period_d", "t0_btjd", "k", "b", "T14_d", "depth", "n_transits", "snr_target",
        "expected_snr", "found", "recovered", "matched", "n_false_alarms", "seconds"]
    assert list(inj.inj_id) == ["inj0000", "inj0001"] and set(inj.tic) == {111}
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["set_name"] == "calib-injections" and meta["n"] == 2 and meta["seed"] == 7
    assert (run_dir / "report.md").exists() and (run_dir / "inj" / "inj0000" / "candidates.jsonl").exists()
    assert (run_dir / "inj" / "inj0001" / "checks.jsonl").exists()
    with pytest.raises(FileExistsError):
        blindtest.inject_run(n=2, seed=7, run_id="inj1")


def test_inject_run_recovers_a_deep_transit(monkeypatch, tmp_data):
    setup_run(tmp_data, monkeypatch, {111: lambda t: noisy_flux(t, seed=5)})
    P, k, b = 5.0, 0.1, 0.2
    aR = 215.03 * (P / 365.25) ** (2 / 3)
    T14 = (P / math.pi) * math.asin(min(1.0, math.sqrt(1 - b * b) / math.sqrt(aR * aR - b * b)))
    t0 = 1001.0

    def fixed(star, stellar, rng):
        times = blindtest.true_times(star, t0, P, T14)
        depth = 1 - fit.transit_model([t0], k, b, t0, T14, P)[0]
        snr = blindtest.expected_snr(star, depth, T14, times)
        return dict(t0=t0, period=P, k=k, b=b, T14=T14, depth=depth, n_transits=len(times), snr_target=snr,
                    expected_snr=snr)

    monkeypatch.setattr(blindtest, "draw_injection", fixed)
    run_dir = blindtest.inject_run(n=1, seed=7, run_id="inj-deep")
    row = pd.read_csv(run_dir / "injections.csv", keep_default_na=False).iloc[0]
    assert row.found and row.recovered
    assert any(not m.endswith(":fail") for m in row.matched.split(";"))
    assert int(row.n_false_alarms) >= 0
    assert "found 1.000, recovered 1.000" in (run_dir / "report.md").read_text()


class Panic(BaseException):
    pass


def test_run_records_panics_and_rejects_duplicates(tmp_data, monkeypatch):
    setup_run(tmp_data, monkeypatch, {222: lambda t: noisy_flux(t, seed=3)})

    def boom(star):
        raise Panic("rust panic")

    monkeypatch.setattr(search, "search_star", boom)
    targets = pd.DataFrame({"tic": [222], "sectors": [[1]]})
    run_dir = blindtest.run_targets(targets, "r5", DAY, invert=False)
    err = [json.loads(x) for x in (run_dir / "errors.jsonl").read_text().splitlines()]
    assert len(err) == 1 and err[0]["stage"] == "search" and "Panic" in err[0]["error"]
    with pytest.raises(ValueError, match="222"):
        blindtest.run_targets(pd.DataFrame({"tic": [222, 222], "sectors": [[1], [1]]}), "r6", DAY)


def test_star_urls_duplicate_check_is_linear(tmp_data):
    import time
    n = 40_000
    write_manifest(tmp_data, {t: [1] for t in range(1, n + 1)})
    targets = pd.DataFrame({"tic": list(range(1, n + 1)), "sectors": [[1]] * n})
    t0 = time.monotonic()
    assert len(blindtest.star_urls(targets)) == n
    assert time.monotonic() - t0 < 10
    with pytest.raises(ValueError, match=r"duplicate TICs in targets: \[5\]"):
        blindtest.star_urls(pd.DataFrame({"tic": [5, 6, 5], "sectors": [[1]] * 3}))
