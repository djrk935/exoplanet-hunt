"""Vetting checks on synthetic one-sector stars built in memory (task 9 rulings, section 16). Each star is built
once per module."""
import json
from dataclasses import replace

import numpy as np
import pytest
from transitleastsquares.transit_model import light_curve

from exoplanets import checks, config, fit, prepare
from exoplanets.checks import CheckResult, p_cov, read_checks, redetrend, run_checks, verdict, write_checks
from exoplanets.search import CADENCE_D, Candidate, Event
from synth import box, make_time

LEVEL, BKG = 5000.0, 100.0  # e-/s
START, DAYS = 1325.3, 26.0  # make_time(START, DAYS) has data in [0, 12.5) and (13.5, 26) d after START
P, K, B = 3.0, 0.06, 0.3  # the clean planet around rho* = 1
T_FIRST = START + 2.3  # transits at +2.3 + 3k d: each at least 0.8 d from an edge or the gap
TRANSITS = T_FIRST + P * np.arange(8)
T_MONO = START + 6.3
CHK_KEYS = {
    "chk_edge_t14", "chk_edge_coverage", "chk_edge_share", "chk_edge_fail_t14", "chk_dump_t14", "chk_bkg_sigma",
    "chk_bkg_frac", "chk_shape_box_dchi2", "chk_shape_step_dbic", "chk_size_rp_fail", "chk_size_rp_flag",
    "chk_size_kb_fail", "chk_size_kb_flag", "chk_size_crowd", "chk_size_dchi2", "chk_density_q", "chk_density_dchi2",
    "chk_density_short", "chk_density_max_duty", "chk_centroid_S", "chk_centroid_flag_arcsec",
    "chk_centroid_fail_arcsec", "chk_odd_even_z", "chk_odd_even_fail_z", "chk_duo_depth_sys", "chk_sec_snr",
    "chk_sec_depth", "chk_sec_any_snr", "chk_sec_consistent_z", "chk_sec_consistent_sys", "chk_sec_albedo",
    "chk_sec_albedo_thermal",
}


def a_rs(period, rho=1.0):
    return 215.03 * rho ** (1 / 3) * (period / 365.25) ** (2 / 3)


def t14(period, k, b, rho=1.0):
    """T14 (d) of a circular orbit."""
    a = a_rs(period, rho)
    return period / np.pi * np.arcsin(np.sqrt((1 + k) ** 2 - b ** 2) / np.sqrt(a ** 2 - b ** 2))


def transit(t, t0, period, k, b, rho=1.0):
    """Limb-darkened transit light curve (R11), one transit per period."""
    a = a_rs(period, rho)
    return light_curve(t, t0, period, k, a, np.degrees(np.arccos(b / a)), 0.0, 90.0, fit.U_LD, "quadratic")


def make_star(tic, model, seed=0, quality=None, nan=None, starts=(START,), crowdsap=(1.0,)):
    """A sector of DAYS from each start: PDCSAP = SAP = LEVEL * model(t) * (1 + 3e-4 white noise), NaN where nan(t);
    SAP_BKG at 1% noise, MOM_CENTR at 1e-3 px noise, and each sector's CROWDSAP."""
    rng = np.random.default_rng(seed)
    sectors = []
    for s, (start, crowd) in enumerate(zip(starts, crowdsap), 1):
        t = make_time(start, DAYS)
        n = t.size
        f = LEVEL * model(t) * (1 + 3e-4 * rng.standard_normal(n))
        if nan is not None:
            f[nan(t)] = np.nan
        q = np.zeros(n, np.int32) if quality is None else quality(t)
        sectors.append(prepare.SectorData(s, t, f, np.full(n, LEVEL * 3e-4), f, BKG * (1 + 0.01 * rng.standard_normal(n)),
                                          10 + 1e-3 * rng.standard_normal(n), 20 + 1e-3 * rng.standard_normal(n), q,
                                          crowd, 1.0))
    return prepare.build_star(tic, sectors)


def candidate(star, kind, times, duration, depth, period=None, snr=50.0):
    """A hand-built candidate with an event of window 1.0 at each time."""
    events = [Event(star.tic, float(x), duration, depth, snr, snr, 1.0, 1, int(duration / CADENCE_D), 1.0, np.inf)
              for x in times]
    return Candidate(f"{star.tic}-{kind}-{times[0]:.3f}", star.tic, kind, events, period, [], float(times[0]),
                     duration, depth, float(snr * np.sqrt(len(times))), None)


def st(star):
    return dict(tic=star.tic, rad=1.0, mass=1.0, rho=1.0, teff=5800.0, tmag=10.0, contratio=0.0, lumclass="DWARF")


def by_name(results, name):
    return next(r for r in results if r.name == name)


def in_transit(star, cand):
    return np.abs((star.time - cand.t0 + P / 2) % P - P / 2) < cand.duration / 2


@pytest.fixture(scope="module")
def clean():
    star = make_star(1, lambda t: transit(t, T_FIRST, P, K, B))
    return star, candidate(star, "periodic", TRANSITS, t14(P, K, B), K ** 2, period=P, snr=100.0)


@pytest.fixture(scope="module")
def clean_results(clean):
    return run_checks(*clean, st(clean[0]))


# a mono with the 0.078-d transit of a 1-d orbit (P_est ~ 1 d), and momentum dumps on the two cadences nearest
# t0 + 0.05 d
@pytest.fixture(scope="module")
def short_mono():
    def quality(t):
        q = np.zeros(t.size, np.int32)
        q[np.argsort(np.abs(t - T_MONO - 0.05))[:2]] = config.BIT_MOMENTUM_DUMP
        return q

    one = lambda t: np.where(np.abs(t - T_MONO) < 0.5, transit(t, T_MONO, 1.0, K, B), 1.0)
    star = make_star(2, one, seed=2, quality=quality)
    cand = candidate(star, "mono", [T_MONO], t14(1.0, K, B), K ** 2)
    return {r.name: r for r in run_checks(star, cand, st(star))}


# 1% deep (k = 0.1) on the clean planet's orbit
@pytest.fixture(scope="module")
def deep():
    star = make_star(8, lambda t: transit(t, T_FIRST, P, 0.1, B), seed=8)
    return star, candidate(star, "periodic", TRANSITS, t14(P, 0.1, B), 0.01, period=P, snr=300.0)


# T14 = 0.2 boxes: 0.3 d after the first cadence; 0.6 d before the mid-sector gap; with 40% of the in-transit
# cadences NaN in one 0.08-d block; with 10% NaN
EDGE_DIPS = START + np.array([0.3, 11.9, 4.0, 8.0])


@pytest.fixture(scope="module")
def edge_star():
    nan = lambda t: (np.abs(t - EDGE_DIPS[2] + 0.01) < 0.04) | (np.abs(t - EDGE_DIPS[3]) < 0.01)
    return make_star(10, lambda t: np.prod([box(t, x, 0.2, 2000e-6) for x in EDGE_DIPS], axis=0), seed=10, nan=nan)


@pytest.fixture(scope="module")
def edge_results(edge_star):
    return [by_name(run_checks(edge_star, candidate(edge_star, "mono", [x], 0.2, 2000e-6), st(edge_star)), "gap_edge")
            for x in EDGE_DIPS]


def test_clean_planet_passes(clean_results):
    # every check passes on evidence: none of the nine is a skip
    assert [r.name for r in clean_results] == list(checks.NAMES)
    assert {r.name: r.status for r in clean_results} == dict.fromkeys(checks.NAMES, "pass")
    assert verdict(clean_results) == "pass"


def test_momentum_dump_flags(short_mono):
    assert short_mono["momentum_dump"].status == "flag" and short_mono["momentum_dump"].value == 1.0


def test_odd_even_fails():
    depth = lambda t: np.where(np.rint((t - T_FIRST) / P) % 2 == 0, 2000e-6, 1000e-6)
    model = lambda t: 1 - depth(t) * (np.abs((t - T_FIRST + P / 2) % P - P / 2) <= 0.12 / 2)
    star = make_star(3, model, seed=3)
    r = by_name(run_checks(star, candidate(star, "periodic", TRANSITS, 0.12, 1500e-6, period=P), st(star)), "odd_even")
    assert r.status == "fail" and r.value > config.TH["chk_odd_even_fail_z"]


def test_secondary_fails():
    # an EB at P = 3 d around rho* = 1, so A_g > 1.5 and the thermal exception cannot apply
    T = t14(P, 0.1, B)
    secondary = lambda t: box((t - T_FIRST) % P - P / 2, 0.0, T, 3000e-6)
    star = make_star(4, lambda t: transit(t, T_FIRST, P, 0.1, B) * secondary(t), seed=4)
    r = by_name(run_checks(star, candidate(star, "periodic", TRANSITS, T, 0.01, period=P, snr=300.0), st(star)),
                "secondary")
    assert r.status == "fail" and r.value > config.TH["chk_sec_depth"]


def test_step_shape_fails():
    star = make_star(5, lambda t: 1 - 1500e-6 * (t > T_MONO), seed=5)
    r = by_name(run_checks(star, candidate(star, "mono", [T_MONO], 0.5, 1500e-6), st(star)), "shape")
    assert r.status == "fail"


@pytest.mark.parametrize("phase", [0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
def test_variable_star_planet_shape_not_fail(phase):
    # P = 60 d, k = 0.035, b = 0.3 around rho* = 1: T14 ~ 0.293 d, SNR ~ 60, on a 0.5%, 4-d sinusoid
    k, period = 0.035, 60.0
    model = lambda t: (1 + 0.005 * np.sin(2 * np.pi * (t - T_MONO) / 4 + phase)) * transit(t, T_MONO, period, k, B)
    star = make_star(6, model, seed=6)
    cand = candidate(star, "mono", [T_MONO], t14(period, k, B), k ** 2, snr=60.0)
    assert by_name(run_checks(star, cand, st(star)), "shape").status != "fail"


def test_size_fails_huge():
    # a limb-darkened fit to a 0.25-deep box gives Rp ~ 50-52, not the 55 of k = 0.5
    star = make_star(7, lambda t: box(t, T_MONO, 0.2, 0.25), seed=7)
    r = by_name(run_checks(star, candidate(star, "mono", [T_MONO], 0.2, 0.25, snr=1000.0), st(star)), "size")
    assert r.status == "fail" and r.value > config.TH["chk_size_rp_fail"] and "guard dchi2" in r.note


def test_centroid_fails(deep, monkeypatch):
    star, cand = deep
    shifted = replace(star, mom_centr1=star.mom_centr1 + 0.2 * in_transit(star, cand))
    assert by_name(run_checks(shifted, cand, st(star)), "centroid").status == "flag"  # v1 flags only
    monkeypatch.setitem(config.TH, "chk_centroid_fail_arcsec", 15.0)
    r = by_name(run_checks(shifted, cand, st(star)), "centroid")
    assert r.status == "fail" and r.value > 15.0


def test_centroid_small_shift_passes(deep):
    star, cand = deep
    shifted = replace(star, mom_centr1=star.mom_centr1 + 3e-4 * in_transit(star, cand))
    assert by_name(run_checks(shifted, cand, st(star)), "centroid").status == "pass"


def test_gap_edge_flags(edge_results):
    near_edge, control = edge_results[:2]
    assert near_edge.status == "flag" and control.status == "pass"


def test_gap_edge_fails_within_the_fail_distance(edge_star, monkeypatch):
    cand = candidate(edge_star, "mono", [EDGE_DIPS[0]], 0.2, 2000e-6)  # 0.3 d = 1.5 T14 after the first cadence
    gap_edge = lambda: by_name(run_checks(edge_star, cand, st(edge_star)), "gap_edge")
    monkeypatch.setitem(config.TH, "chk_edge_fail_t14", 1.0)
    assert gap_edge().status == "flag"
    monkeypatch.setitem(config.TH, "chk_edge_fail_t14", 2.0)
    r = gap_edge()
    assert r.status == "fail" and r.note == "1 of 1 events within 2 T14 of a gap or edge"


def test_gap_edge_coverage_flags(edge_results):
    nan40, nan10 = edge_results[2:]
    assert nan40.status == "flag" and nan10.status == "pass"


def test_background_flags(clean):
    star, cand = clean
    excess = 0.5 * LEVEL * K ** 2  # half the flux deficit, in every in-transit cadence
    bumped = replace(star, sap_bkg=star.sap_bkg + excess * in_transit(star, cand))
    r = by_name(run_checks(bumped, cand, st(star)), "background")
    assert r.status == "flag" and r.value >= config.TH["chk_bkg_frac"]


def test_missing_stellar_params_skip(clean):
    # the clean planet's free-fit k + b is about 0.06 (k 0.059, b -> 0) and its CROWDSAP 1, so no radius-free rule fires
    for stellar in (None, dict(st(clean[0]), rad=np.nan, mass=np.nan, rho=np.nan)):
        res = {r.name: r for r in run_checks(*clean, stellar)}
        assert res["size"].status == "skip" and res["size"].note == "rad missing"
        assert res["density"].status == "skip" and res["density"].note == "rho* missing"


def test_density_fails_background_giant_eb():
    # T14 from a rho = 0.05 host, but the catalogue says rho = 1: q ~ 0.34 < 0.6
    T = t14(P, 0.1, B, rho=0.05)
    star = make_star(14, lambda t: transit(t, T_FIRST, P, 0.1, B, rho=0.05), seed=14)
    r = by_name(run_checks(star, candidate(star, "periodic", TRANSITS, T, 0.01, period=P, snr=300.0), st(star)),
                "density")
    assert r.status == "fail" and r.value < config.TH["chk_density_q"]


def test_density_fails_a_duty_cycle_no_orbit_allows(monkeypatch):
    star = make_star(21, lambda t: np.ones_like(t), seed=21)
    density = lambda cand: by_name(run_checks(star, cand, st(star)), "density")
    wide = candidate(star, "periodic", START + 0.3 + 0.6 * np.arange(40), 0.324, 1e-3, period=0.6)  # D/P 0.54
    planet = candidate(star, "periodic", START + 1.0 + 3.0 * np.arange(8), 0.1, 1e-3, period=3.0)  # D/P 0.033
    mono = candidate(star, "mono", [T_MONO], 0.324, 1e-3)  # no period: the rule does not apply
    monkeypatch.setitem(config.TH, "chk_density_max_duty", np.inf)
    off = [density(c) for c in (wide, planet, mono)]
    assert "D/P" not in off[0].note
    monkeypatch.setitem(config.TH, "chk_density_max_duty", 1 / 3)
    r = density(wide)
    assert r.status == "fail" and r.value == pytest.approx(0.54) and r.note == "D/P 0.540 > 0.333"
    assert [(r.status, r.note) for r in map(density, (planet, mono))] == [(r.status, r.note) for r in off[1:]]


def test_density_mono_short_flags(short_mono):
    r = short_mono["density"]
    assert r.status == "flag" and r.value < 1 / config.TH["chk_density_short"]


def test_odd_even_mono_skips(short_mono):
    assert short_mono["odd_even"].status == "skip" and short_mono["odd_even"].note == "mono: no pair"


def test_p_cov_exact():
    # data in [0, 10) and [20, 30) d, a transit at 5 d: P <= 12.5 puts t0 + 2P on data, while for 12.5 < P < 15
    # t0 + P falls in the gap and t0 + 2P past the end
    t = np.r_[np.arange(0, 10, CADENCE_D), np.arange(20, 30, CADENCE_D)]
    assert p_cov(t, np.ones(t.size, bool), 5.0, 0.2) == pytest.approx(12.5, abs=1e-3)
    # one stretch: every P < 5 d puts a transit on it, so P_cov is the 5-d cap
    first = t < 15
    assert p_cov(t, first, 5.0, 0.2) == pytest.approx(5.0, abs=1e-3)


def test_verdict_rule():
    r = lambda status: CheckResult("x", status, None, "", "")
    assert verdict([r("pass"), r("flag"), r("fail"), r("skip")]) == "fail"
    assert verdict([r("pass"), r("skip"), r("flag")]) == "flag"
    assert verdict([r("pass"), r("skip")]) == "pass"
    assert verdict([r("skip")]) == "pass"


def test_check_error_flags(clean, monkeypatch):
    def broken(ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr(checks, "_odd_even", broken)
    res = run_checks(*clean, st(clean[0]))
    assert [r.name for r in res] == list(checks.NAMES)
    r = by_name(res, "odd_even")
    assert (r.status, r.value, r.note) == ("flag", None, "error: RuntimeError: boom")
    assert all(x.status == "pass" for x in res if x.name != "odd_even")


def test_redetrend_masks(clean, monkeypatch):
    star, cand = clean
    gone = cand.events[3].t0  # a predicted transit whose event is dropped is still left out of the trend fit
    fitted = []
    real = checks.wotan.flatten

    def spy(t, *args, **kw):
        fitted.append(t)
        return real(t, *args, **kw)

    monkeypatch.setattr(checks.wotan, "flatten", spy)
    redetrend(star, replace(cand, events=cand.events[:3] + cand.events[4:]))
    (t,) = fitted
    dist = np.abs(t - gone)
    assert dist.min() >= 0.75 * cand.duration and dist.min() < 0.75 * cand.duration + 0.01
    monkeypatch.undo()
    # a 0.3-d, 1% box at 3e-4 noise keeps its depth to 3% (about 10 sigma)
    star = make_star(20, lambda t: box(t, T_MONO, 0.3, 0.01), seed=20)
    t, f, _ = redetrend(star, candidate(star, "mono", [T_MONO], 0.3, 0.01))
    assert -np.mean(f[np.abs(t - T_MONO) < 0.15] - 1) == pytest.approx(0.01, abs=3e-4)


def test_write_read_checks_round_trip(tmp_path):
    a = [CheckResult(n, "pass", 1.5, f"{n} threshold", "") for n in checks.NAMES]
    b = [CheckResult(n, "skip" if n == "size" else "flag", None, f"{n} threshold", "a note") for n in checks.NAMES]
    write_checks(tmp_path, {"1-mono-1.000": a, "1-duo-2.000": b})
    back = read_checks(tmp_path)
    assert list(back) == ["1-mono-1.000", "1-duo-2.000"] and back == {"1-mono-1.000": a, "1-duo-2.000": b}
    assert [r.name for r in back["1-duo-2.000"]] == list(checks.NAMES)
    lines = [json.loads(x) for x in (tmp_path / "checks.jsonl").read_text().splitlines()]
    assert [x["verdict"] for x in lines] == ["pass", "flag"]
    assert not list(tmp_path.glob("*.part"))
    with pytest.raises(ValueError):  # a NaN that escaped run_checks is never written
        write_checks(tmp_path, {"x": [CheckResult("size", "pass", float("nan"), "", "")]})
    assert read_checks(tmp_path) == back and not list(tmp_path.glob("*.part"))
    with pytest.raises(FileNotFoundError):
        read_checks(tmp_path / "absent")


def errors(results):
    return [r for r in results if r.note.startswith("error:")]


def test_clean_duo_across_two_sectors_passes():
    # the test-6 planet without the sinusoid: transits at +6.3 d (sector 1) and +66.3 d (sector 2, CROWDSAP 0.95),
    # each over a day from any edge or gap
    k, period = 0.035, 60.0
    times = [T_MONO, T_MONO + period]
    star = make_star(23, lambda t: transit(t, T_MONO, period, k, B), seed=23, starts=(START, START + 55.0),
                     crowdsap=(1.0, 0.95))
    T = t14(period, k, B)
    good = star.time[np.isfinite(star.flux)]  # no quality flags here, so these are the vetting-good cadences
    covered = lambda c: np.sum(np.abs(good - c) < T / 2) >= 0.5 * T / CADENCE_D
    aliases = []
    for n in range(1, 11):  # dT/n whose other predicted transits all miss covered data
        p = period / n
        ks = np.arange(np.floor((good[0] - times[0]) / p), np.ceil((good[-1] - times[0]) / p) + 1)
        if not any(covered(times[0] + j * p) for j in ks if j not in (0, n)):
            aliases.append(p)
    assert aliases == pytest.approx([60.0, 30.0, 20.0])
    cand = candidate(star, "duo", times, T, k ** 2, period=aliases[0], snr=60.0)
    cand = replace(cand, aliases=aliases, events=[cand.events[0], replace(cand.events[1], sector=2)])
    res = run_checks(star, cand, st(star))
    assert {r.name: r.status for r in res} == dict.fromkeys(checks.NAMES, "pass")
    assert verdict(res) == "pass" and not errors(res)


def test_others_exclusion_saves_a_mono_beside_a_periodic_planet():
    # a mono planet (the test-6 geometry) 1.5 d from the transits of a k = 0.1 planet on the clean planet's orbit
    k, t_mono = 0.035, START + 6.8
    star = make_star(24, lambda t: transit(t, T_FIRST, P, 0.1, B) * transit(t, t_mono, 60.0, k, B), seed=24)
    three = candidate(star, "periodic", TRANSITS, t14(P, 0.1, B), 0.01, period=P, snr=300.0)
    mono = candidate(star, "mono", [t_mono], t14(60.0, k, B), k ** 2, snr=60.0)
    res = run_checks(star, mono, st(star), others=(three,))
    assert by_name(res, "secondary").status == "pass" and not errors(res)
    # without others, the 3-d dips (about 4.5e-3 over the mono's T14) are inconsistent dips elsewhere
    assert by_name(run_checks(star, mono, st(star)), "secondary").status == "fail"


def test_periodic_others_paths():
    # a 5.3-d planet whose transits (+4.85, 10.15, 15.45, 20.75 d) keep 0.45 d from the clean planet's: its cadences
    # are dropped before folding, while a P/2 candidate on the clean planet's t0 is kept
    t53 = START + 4.85
    star = make_star(25, lambda t: transit(t, T_FIRST, P, K, B) * transit(t, t53, 5.3, 0.05, B), seed=25)
    three = candidate(star, "periodic", TRANSITS, t14(P, K, B), K ** 2, period=P, snr=100.0)
    other = candidate(star, "periodic", t53 + 5.3 * np.arange(4), t14(5.3, 0.05, B), 0.05 ** 2, period=5.3)
    half = replace(three, id="25-periodic-half", period=P / 2)
    res = run_checks(star, three, st(star), others=(other, half))
    assert by_name(res, "secondary").status == "pass" and not errors(res)


def test_box_bic_finite_without_a_dip():
    # a 0.3-d, 500 ppm bump under a 0.2-d mono: every grid box comes out with a negative depth, so the box takes
    # depth 0 (the baseline alone) instead of an infinite BIC (R36)
    star = make_star(26, lambda t: box(t, T_MONO, 0.3, -500e-6), seed=26)
    cand = candidate(star, "mono", [T_MONO], 0.2, 500e-6)
    t, f, err = redetrend(star, cand)
    near = np.abs(t - T_MONO) <= 5.0
    bic = fit.fit_alternatives(t[near] - T_MONO, f[near], err[near], 0.0, 0.2, bin_width=fit.bin_width(0.2))
    assert np.isfinite(bic["box"])
    ctx = checks._Context(star, cand, st(star), ())
    assert np.isfinite(checks._step_dbic(ctx, T_MONO))
    shape = by_name(run_checks(star, cand, st(star)), "shape")
    assert shape.value is not None or not ctx.free_fit["ok"]


def test_thresh_is_config_th():
    assert checks.THRESH is config.TH and CHK_KEYS <= set(config.TH)


def test_only_numeric_errors_fail_a_fit_start(monkeypatch):
    t = 1000 + np.arange(-0.5, 0.5, 2 / 1440)
    f = fit.transit_model(t, 0.1, 0.3, 1000.0, 0.15) + 3e-4 * np.random.default_rng(1).standard_normal(t.size)
    err = np.full(t.size, 3e-4)

    def raising(exc):
        def least_squares(*a, **k):
            raise exc
        return least_squares

    monkeypatch.setattr(fit, "least_squares", raising(np.linalg.LinAlgError("singular")))
    r = fit.fit_transit(t, f, err, 1000.0, 0.15)
    assert not r["ok"] and r["note"] == "every start failed: LinAlgError: singular"
    monkeypatch.setattr(fit, "least_squares", raising(TypeError("a programming error")))
    with pytest.raises(TypeError):  # never silently becomes a failed fit, which would make size and density skip
        fit.fit_transit(t, f, err, 1000.0, 0.15)
