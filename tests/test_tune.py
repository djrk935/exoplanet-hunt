"""Offline threshold tuning (Task 13 rulings R48): the duo-to-mono release, the counts on a tiny synthetic run and the
refusal of a run of another set. No network, no light curves: star building and the checks are stubbed."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from exoplanets import blindtest, checks, config, prepare, search, tune
from exoplanets.checks import CheckResult, write_checks
from exoplanets.search import Event, write_candidates

OFF = 2457000.0
NAN = float("nan")


def ev(t0, snr, tic=1, sector=1):
    return Event(tic, t0, 0.1, 0.001, snr, snr, 1.0, sector, 72, 5.0, 5.0)


def joint(kind, events, period=None):
    aliases = [period] if kind == "duo" else []
    return search._joint(events[0].tic, kind, events, period, aliases, events[0].t0)


def test_cut_releases_duo_events_as_monos():
    p = joint("periodic", [ev(100.0, 9.0), ev(110.0, 9.0), ev(120.0, 9.0)], 10.0)
    e1, e2, e3, e4 = ev(205.0, 8.0), ev(233.0, 11.0, sector=2), ev(262.0, 12.0, sector=3), ev(140.0, 13.0)
    d12, d23, d43 = joint("duo", [e1, e2], 28.0), joint("duo", [e2, e3], 29.0), joint("duo", [e4, e3], 122.0)
    m5 = joint("mono", [ev(304.5, 10.5)])
    cands = search._assign_ids([p, d12, d23, d43, m5])  # hypot: d12 13.6, d23 16.3, d43 17.7; e4 is on p's transit

    loose = tune.cut(cands, 10.0, 9.8)
    assert len(loose) == 5 and all(a is b for a, b in zip(loose, cands))
    assert [c.id for c in tune.cut(cands, 10.0, 14.0)] == [p.id, d23.id, d43.id, m5.id]  # e2 stays in d23
    got = tune.cut(cands, 10.0, 17.0)  # e2 is free now; e1 is below mono_candidate, e3 still in d43
    assert [c.id for c in got] == [p.id, d43.id, "1-mono-233.000", m5.id]
    assert got[2] == search._assign_ids([search._joint(1, "mono", [e2], None, [], 233.0)])[0]
    got = tune.cut(cands, 12.0, 18.0)  # e3 freed; e4 belongs to p; e2 and the stored mono fall below 12
    assert [(c.kind, c.t0) for c in got] == [("periodic", 100.0), ("mono", 262.0)]


# ---------------------------------------------------------------- a tiny calibration run and injection run

# the runs' thresholds: today's defaults before tuning, written before the keys in tune.NEUTRAL existed
LOOSE = {**{k: v for k, v in config.TH.items() if k not in tune.NEUTRAL}, "mono_candidate": 10.0,
         "duo_combined": 9.8, "chk_sec_consistent_z": 3.0}
VERDICT = {}  # candidate id -> verdict under the loose thresholds
EDGY = set()  # candidate ids that the gap_edge fail rule fails
SHARED = set()  # periodic candidate ids whose secondary check fails while a mono or duo shares the star
SEEN = {}  # candidate id -> ids of the others it was first checked with


def fake_checks(star, cand, stellar, others=()):
    SEEN.setdefault(cand.id, {o.id for o in others})  # the first call: the loose cuts come first in the grid
    if cand.id in SHARED:
        return [CheckResult("secondary", "fail" if any(o.kind != "periodic" for o in others) else "flag", None, "", "")]
    status = "fail" if config.TH["chk_edge_fail_t14"] > 0 and cand.id in EDGY else VERDICT[cand.id]
    return [CheckResult("gap_edge", status, None, "", "")]


def mono(tic, t0, snr):
    return search._assign_ids([joint("mono", [ev(t0, snr, tic)])])[0]


def write_run(d, cands, set_name, extra=()):
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"set_name": set_name, "invert": True, "catalog_day": "2026-12-24"}))
    (d / "th.json").write_text(json.dumps({"overrides": {"mono_candidate": 10.0, "duo_combined": 9.8}, "TH": LOOSE}))
    write_candidates(d, cands)
    write_checks(d, {c.id: [CheckResult("gap_edge", VERDICT[c.id], None, "", "")] for c in cands})
    for sub, cs in extra:
        write_candidates(d / sub, cs)
        write_checks(d / sub, {c.id: [CheckResult("gap_edge", VERDICT[c.id], None, "", "")] for c in cs})


@pytest.fixture
def runs(tmp_data, monkeypatch):
    """Null stars 1, 2 and 5, host 3 (planet A, recovered), FP star 4. Star 1: monos of snr 11 (gap_edge fails it) and
    16 and a duo of 12.0; star 2: a mono of 12 and a periodic candidate that fails only beside it. Inverted copies: a
    mono of 12 on star 1 and of 20 on star 3 (gap_edge fails it). Injections: inj0000 into star 1 (5.5 R_earth, SNR 20,
    its mono of 12 fails gap_edge), inj0001 into star 2 (54.5 R_earth: not a planet), inj0002 into star 2 (10.9
    R_earth, SNR 12, missed), inj0003 into star 5 (no radius: counted)."""
    VERDICT.clear(), EDGY.clear(), SHARED.clear(), SEEN.clear()
    m11, m16, m2 = mono(1, 1010.0, 11.0), mono(1, 1020.0, 16.0), mono(2, 1090.0, 12.0)
    m_inv1, m_inv3 = mono(1, 1040.0, 12.0), mono(3, 1050.0, 20.0)
    duo = search._assign_ids([joint("duo", [ev(1030.0, 8.0, 1), ev(1060.0, 9.0, 1, 2)], 30.0)])[0]
    pa = search._assign_ids([joint("periodic", [ev(1001.0 + 5 * k, 30.0, 3) for k in range(4)], 5.0)])[0]
    pf = search._assign_ids([joint("periodic", [ev(1002.0 + 4 * k, 30.0, 4) for k in range(4)], 4.0)])[0]
    p2 = search._assign_ids([joint("periodic", [ev(1007.0 + 7 * k, 9.0, 2) for k in range(3)], 7.0)])[0]
    i0, i1, i3 = mono(1, 1003.0, 12.0), mono(2, 1004.0, 25.0), mono(5, 1005.0, 18.0)
    VERDICT.update({m11.id: "flag", m16.id: "flag", duo.id: "flag", pa.id: "pass", pf.id: "flag", m_inv1.id: "flag",
                    m_inv3.id: "flag", i0.id: "flag", i1.id: "flag", i3.id: "pass", p2.id: "fail", m2.id: "flag"})
    EDGY.update({m11.id, m_inv3.id, i0.id})
    SHARED.add(p2.id)

    root = tmp_data / "runs"
    write_run(root / "calib-x", [m11, m16, duo, pa, pf, p2, m2], "calib", [("inverted", [m_inv1, m_inv3])])
    tics = [1, 2, 3, 4, 5]
    rad = {1: 1.0, 2: 10.0, 3: 1.0, 4: 1.0, 5: None}
    (root / "calib-x" / "stellar.jsonl").write_text("".join(json.dumps({"tic": t, "rad": rad[t]}) + "\n" for t in tics))
    pd.DataFrame({"tic": tics, "prepare_s": 1.0, "search_s": 1.0, "checks_s": 1.0, "novelty_s": 0.0, "invert_s": 1.0,
                  "total_s": 4.0}).to_csv(root / "calib-x" / "timing.csv", index=False)
    inj = root / "inj-x"
    write_run(inj, [], "calib-injections")
    rows = [("inj0000", 1, 1003.0, 0.05, 20.0, [i0]), ("inj0001", 2, 1004.0, 0.05, 30.0, [i1]),
            ("inj0002", 2, 1006.0, 0.01, 12.0, []), ("inj0003", 5, 1005.0, 0.5, 25.0, [i3])]
    for inj_id, _, _, _, _, cs in rows:
        write_candidates(inj / "inj" / inj_id, cs)
        write_checks(inj / "inj" / inj_id, {c.id: [CheckResult("gap_edge", VERDICT[c.id], None, "", "")] for c in cs})
    pd.DataFrame([dict(inj_id=i, tic=t, period_d=300.0, t0_btjd=t0, k=k, b=0.2, T14_d=0.2, expected_snr=s,
                       found=bool(cs), recovered=bool(cs)) for i, t, t0, k, s, cs in rows]
                 ).to_csv(inj / "injections.csv", index=False)
    lab = tmp_data / "blindtest" / "labels"
    lab.mkdir(parents=True)
    row = lambda tic, cat, name="", P=NAN, e=NAN, disp="": dict(
        tic=tic, category=cat, name=name, period_d=P, epoch_bjd=e, duration_h=3.0, depth_ppm=1000.0, disposition=disp)
    pd.DataFrame([row(1, "null"), row(2, "null"), row(3, "host", "A", 5.0, OFF + 1001.0, "CP"),
                  row(4, "fp", "F", 4.0, OFF + 1002.0, "FP"), row(5, "null")]).to_csv(lab / "calib.csv", index=False)
    (tmp_data / "blindtest" / "calib").mkdir()
    pd.DataFrame({"tic": tics, "sectors": "1"}).to_csv(tmp_data / "blindtest" / "calib" / "targets.csv", index=False)

    stub = SimpleNamespace(time=1000.0 + np.arange(0, 100, 2 / 1440), good=np.ones(100 * 720, bool))
    monkeypatch.setattr(blindtest, "star_urls", lambda targets: {int(t): [] for t in targets.tic})
    monkeypatch.setattr(tune, "_star", lambda tic, urls, params=None: stub)
    monkeypatch.setattr(prepare, "load_star", lambda tic: stub)  # for blindtest.score
    monkeypatch.setattr(blindtest, "invert", lambda star: star)
    monkeypatch.setattr(blindtest, "expected_snr", lambda *a, **k: 20.0)
    monkeypatch.setattr(checks, "run_checks", fake_checks)
    monkeypatch.setattr(tune, "MONO", (10.0, 15.0))
    monkeypatch.setattr(tune, "DUO", (9.8, 13.0))
    monkeypatch.setattr(tune, "VET", ({"chk_edge_fail_t14": 0.0}, {"chk_edge_fail_t14": 0.25},
                                      {"chk_sec_consistent_z": 1.0}))  # the last keeps the runs' gap_edge rule
    return SimpleNamespace(m11=m11, m16=m16, duo=duo)


def test_counts_on_a_tiny_run(runs, monkeypatch):
    monkeypatch.setitem(config.TH, "chk_edge_fail_t14", 0.25)  # a tuned config.TH leaves the runs' thresholds alone
    grid, mismatches = tune.evaluate("calib-x", "inj-x", workers=1)
    assert mismatches == []
    assert SEEN[runs.m16.id] == {runs.m11.id, runs.duo.id}  # checked with the star's other surviving candidates
    g = grid.set_index(["mono_candidate", "duo_combined", "chk_edge_fail_t14", "chk_sec_consistent_z"])
    loose = g.loc[(10.0, 9.8, 0.0, 3.0)]
    assert (loose.fa_null, loose.fa_null_rate, loose.fa_inv, loose.fa_inv_rate) == (4, 4 / 3, 2, 0.4)  # 3 null, 5 all
    assert (loose.recovery_all, loose.recovery_snr15, loose.fp_rejection, loose.fp_detected) == (1.0, 1.0, 1.0, 1)
    assert np.isnan(loose.fa_rejection)
    # planet-sized: inj0000 (SNR 20, recovered), inj0002 (SNR 12, missed), inj0003 (no radius, SNR 25, recovered)
    assert (loose.inj_ps_rec15, loose.inj_ps_rec, loose.inj_rec15, loose.inj_rec) == (1.0, 2 / 3, 1.0, 0.75)
    r = blindtest.score("calib", "calib-x")  # the same counts as the harness's own score
    assert (r["false_alarms_per_null_star"], r["false_alarms_per_inverted_star"], r["recovery_snr15"],
            r["fp_rejection"]) == (loose.fa_null_rate, loose.fa_inv_rate, loose.recovery_snr15, loose.fp_rejection)

    edge = g.loc[(10.0, 9.8, 0.25, 3.0)]  # the snr-11 mono, the inverted snr-20 mono and inj0000's mono fail
    assert (edge.fa_null, edge.fa_inv, edge.inj_ps_rec15, edge.inj_ps_rec, edge.inj_rec15) == (3, 1, 0.5, 1 / 3, 2 / 3)
    sec = g.loc[(10.0, 9.8, 0.0, 1.0)]  # no fake check reads it: the loose counts, with one more changed threshold
    assert (sec.fa_null, sec.fa_inv, sec.inj_rec) == (loose.fa_null, loose.fa_inv, loose.inj_rec)
    assert (loose.rules, edge.rules, sec.rules) == (0, 1, 1)
    cut = g.loc[(15.0, 13.0, 0.0, 3.0)]  # monos below 15 and the duo (12.0) drop: the snr-16 mono stays, and star 2's
    assert (cut.fa_null, cut.fa_inv, cut.inj_ps_rec15, cut.inj_rec) == (2, 1, 0.5, 0.5)  # periodic, alone, flags

    VERDICT[runs.m16.id] = "pass"  # a re-run that disagrees with the stored verdict is reported
    assert tune.evaluate("calib-x", "inj-x", workers=1)[1] == [("calib-x", runs.m16.id, "flag", "pass")]


def test_main_writes_the_grid_and_the_choice(runs, monkeypatch, capsys):
    real = tune.evaluate
    monkeypatch.setattr(tune, "evaluate", lambda *a: real(*a, workers=1))  # spawned workers would miss the stubs
    for k, v in dict(mono_candidate=15.0, duo_combined=13.0, chk_edge_fail_t14=0.0, chk_sec_consistent_z=3.0).items():
        monkeypatch.setitem(config.TH, k, v)  # puts config.TH's own set on the tiny grid
    assert tune.main(["calib-x", "inj-x"]) == 0
    out, = (config.DATA_DIR / "tuning").iterdir()
    assert len(pd.read_csv(out / "grid.csv")) == 2 * 2 * 3
    assert json.loads((out / "chosen.json").read_text())["feasible"] is False  # 3 null stars: one FA is 0.33
    assert "config.TH" in capsys.readouterr().out
    out.rename(out.with_name("first"))
    monkeypatch.setattr(tune, "choose", lambda grid: (grid.iloc[1], 0.05))
    assert tune.main(["calib-x", "inj-x"]) == 0
    chosen = json.loads(next(p for p in (config.DATA_DIR / "tuning").iterdir() if p.name != "first")
                        .joinpath("chosen.json").read_text())
    assert chosen["TH"] == dict(mono_candidate=10.0, duo_combined=9.8, chk_edge_fail_t14=0.25,
                                chk_sec_consistent_z=3.0)
    assert "chosen (FA <= 0.05)" in capsys.readouterr().out


def test_refuses_a_run_of_another_set(tmp_data):
    for name, set_name in (("t1", "test"), ("i1", "calib")):
        (tmp_data / "runs" / name).mkdir(parents=True)
        (tmp_data / "runs" / name / "run.json").write_text(json.dumps({"set_name": set_name}))
    with pytest.raises(ValueError, match="'test'"):
        tune.evaluate("t1", "i1", workers=1)
    (tmp_data / "runs" / "c1").mkdir()
    (tmp_data / "runs" / "c1" / "run.json").write_text(json.dumps({"set_name": "calib"}))
    with pytest.raises(ValueError, match="'calib'.*'calib-injections'"):
        tune.evaluate("c1", "i1", workers=1)


def test_choose_keeps_the_margin_and_the_simpler_set_and_frontier_trades_inverted_fas():
    base = dict(mono_candidate=10.0, duo_combined=9.8, chk_edge_fail_t14=0.0, rules=0, fa_null=2, fa_null_rate=0.04,
                fa_inv=7, fa_inv_rate=7 / 192, recovery_snr15=0.95, fp_rejection=0.9, fa_rejection=NAN,
                inj_ps_rec15=0.70, inj_ps_rec=0.6, recovery_all=0.8)
    g = pd.DataFrame([base,  # 0: inside the 0.04 margin
                      dict(base, mono_candidate=12.0, fa_inv=9, fa_inv_rate=9 / 192, inj_ps_rec15=0.74),  # 1: 0.05 only
                      dict(base, chk_edge_fail_t14=0.25, rules=1, inj_ps_rec15=0.715),  # 2: one more rule
                      dict(base, mono_candidate=11.0, recovery_snr15=0.85, inj_ps_rec15=0.9),  # 3: misses recovery
                      dict(base, mono_candidate=13.0, fa_inv=8, fa_inv_rate=8 / 192, inj_ps_rec15=0.65)])  # 4
    row, lim = tune.choose(g)
    assert (row.name, lim) == (0, 0.04)  # the margin costs 2.5 points; the rule buys only 1.5, so the simpler set wins
    g.loc[2, "inj_ps_rec15"] = 0.73
    assert tune.choose(g)[0].name == 2  # 3 points: the rule earns its place
    g.loc[1, "inj_ps_rec15"] = 0.80
    row, lim = tune.choose(g)
    assert (row.name, lim) == (1, 0.05)  # the margin would cost 7 points
    assert tune.choose(g.assign(fa_inv_rate=0.06)) == (None, None)
    assert list(tune.frontier(g).index) == [0, 1, 2]  # 8 inverted FAs buy nothing over 7; rule sets kept apart
