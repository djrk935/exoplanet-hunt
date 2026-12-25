"""Search stage on synthetic stars built through prepare_star; each star is built once per module."""
from dataclasses import replace

import numpy as np
import pytest

from exoplanets import config, engine, search
from exoplanets.prepare import load_star, prepare_star
from exoplanets.search import (Candidate, Event, find_events, find_periodic, link_events, local_sigma,
                               read_candidates, search_star, write_candidates)
from synth import box, make_time, noisy_flux, write_sector_fits

LEVEL = 5000.0
START = {1: 1325.3, 2: 1353.2, 3: 1381.5, 4: 1410.9, 5: 1438.0, 68: 3155.0}  # sector start times, BTJD
T_MONO = START[2] + 6.0
T_DUO, DT_DUO = START[1] + 8.0, 81.3  # second box in sector 4; t + DT/2 lands on sector 2 data
T_GAP = (START[1] + 9.0, START[68] + 7.0)
P_PER, T_PER, D_PER = 3.7, START[1] + 1.3, 0.12
P_TWO, T_TWO, D_TWO = 5.3, START[1] + 2.1, 0.15  # the second planet of the two-planet star
P_C, T_C, D_C = 5.5, START[1] + 2.45, 0.15  # the two-signal star's second signal: >= 0.75 d from every first one
P_HOT, D_HOT = 1.1, 0.1  # the many-transit star
P_FAR = 87.14  # the far-transit star: transits in sectors 1 and 4, and in sector 68, 21 periods on
P_SHORT, T_SHORT, D_SHORT = 1.3, START[1] + 0.7, 0.08  # a BLS-only short-period signal
T_LONG = T_SHORT + 25 * P_SHORT + 0.20  # a 0.5-d dip 0.20 d from one of its transits
P_BLS, T_BLS = 35.0, 1357.0  # a BLS-only signal whose first transit falls in the missing sector 2
T_RED, T_ISO = START[1] + 7.0, START[1] + 20.0  # dips with and without 3 d of extra noise around them


def _star(tic, sectors, model=lambda t: 1.0, rel_noise=3e-4, seed=0, invert=False, dump_at=None):
    """Write SPOC-like sectors (flux mirrored about LEVEL if invert, a bit-32 cadence nearest dump_at),
    prepare them and load the star. rel_noise is one value or a dict by sector."""
    paths = []
    for s in sectors:
        t = make_time(START[s])
        noise = rel_noise[s] if isinstance(rel_noise, dict) else rel_noise
        f = noisy_flux(t, level=LEVEL, rel_noise=noise, seed=seed + s) * model(t)
        if invert:
            f = 2 * LEVEL - f
        q = np.zeros(t.size, np.int32)
        if dump_at is not None and t[0] <= dump_at <= t[-1]:
            q[np.argmin(np.abs(t - dump_at))] = config.BIT_MOMENTUM_DUMP
        paths.append(write_sector_fits(config.DATA_DIR / "raw" / f"{tic}_{s}.fits", s, t, f,
                                       pdcsap_err=np.full(t.size, LEVEL * noise), quality=q))
    prepare_star(tic, paths)
    return load_star(tic)


def _periodic(t):
    return box((t - T_PER + P_PER / 2) % P_PER - P_PER / 2, 0.0, D_PER, 800e-6)


@pytest.fixture(scope="module", autouse=True)
def data_dir(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "DATA_DIR", tmp_path_factory.mktemp("data"))
        yield


@pytest.fixture(scope="module")
def mono_star():
    return _star(101, [1, 2, 3], lambda t: box(t, T_MONO, 10 / 24, 3000e-6))


@pytest.fixture(scope="module")
def duo_star():
    d = config.durations(1.0)[17]  # a grid duration, so the best box is centred on the dip
    return _star(102, [1, 2, 4], lambda t: box(t, T_DUO, d, 2000e-6) * box(t, T_DUO + DT_DUO, d, 2000e-6),
                 dump_at=T_DUO)


@pytest.fixture(scope="module")
def duo_cands(duo_star):
    return search_star(duo_star)


# per-transit SNR about 5: below the event floor, so only the BLS can find it
@pytest.fixture(scope="module")
def periodic_star():
    return _star(103, [1, 2, 3], _periodic, rel_noise=1.5e-3, seed=30)


@pytest.fixture(scope="module")
def inverted_star():
    return _star(104, [1, 2, 3], _periodic, rel_noise=1.5e-3, seed=30, invert=True)


# per-transit SNR about 25: every transit is also an event
@pytest.fixture(scope="module")
def strong_periodic_star():
    return _star(106, [1, 2, 3], _periodic, seed=60)


@pytest.fixture(scope="module")
def two_planet_star():
    second = lambda t: box((t - T_TWO + P_TWO / 2) % P_TWO - P_TWO / 2, 0.0, D_TWO, 1200e-6)
    return _star(107, [1, 2, 3], lambda t: _periodic(t) * second(t), rel_noise=1.5e-3, seed=70)


@pytest.fixture(scope="module")
def gap_star():
    return _star(105, [1, 68], lambda t: box(t, T_GAP[0], 0.25, 2500e-6) * box(t, T_GAP[1], 0.25, 2500e-6))


# 47 transits at 5000 ppm: their box depths scatter beyond the formal sigma
@pytest.fixture(scope="module")
def many_transit_star():
    return _star(108, [1, 2], lambda t: box((t - 1326.0 + P_HOT / 2) % P_HOT - P_HOT / 2, 0.0, D_HOT, 5000e-6),
                 seed=1)


# a 0.3-d transit pair (between grid durations) whose stronger boxes come from windows 3.5 and 1.0
@pytest.fixture(scope="module")
def cross_window_star():
    return _star(109, [1, 4], lambda t: box(t, T_DUO, 0.3, 350e-6) * box(t, T_DUO + DT_DUO, 0.3, 350e-6), seed=102)


@pytest.fixture(scope="module")
def far_transit_star():
    model = lambda t: box((t - T_DUO + P_FAR / 2) % P_FAR - P_FAR / 2, 0.0, 0.3, 250e-6)
    return _star(110, [1, 4, 68], model, rel_noise={1: 3e-4, 4: 3e-4, 68: 6e-4}, seed=12)


@pytest.fixture(scope="module")
def short_period_star():
    short = lambda t: box((t - T_SHORT + P_SHORT / 2) % P_SHORT - P_SHORT / 2, 0.0, D_SHORT, 600e-6)
    return _star(111, [1, 2], lambda t: short(t) * box(t, T_LONG, 0.5, 3000e-6), rel_noise=1e-3)


@pytest.fixture(scope="module")
def long_period_star():
    model = lambda t: box((t - T_BLS + P_BLS / 2) % P_BLS - P_BLS / 2, 0.0, 0.2, 500e-6)
    return _star(112, [1, 3, 4, 5], model, rel_noise=1e-3, seed=2)


@pytest.fixture(scope="module")
def red_noise_star():
    def model(t):
        red = 1 + 1.2e-3 * np.random.default_rng(7).standard_normal(t.size) * (np.abs(t - T_RED) < 3)
        return box(t, T_RED, 0.2, 600e-6) * red * box(t, T_ISO, 0.2, 390e-6)
    return _star(113, [1], model)


@pytest.fixture(scope="module")
def weak_duo_star():
    d = config.durations(1.0)[17]
    return _star(114, [1, 4], lambda t: box(t, T_DUO, d, 235e-6) * box(t, T_DUO + DT_DUO, d, 235e-6), seed=904)


@pytest.fixture(scope="module")
def two_signal_star():
    # two strong periodic signals of similar depth and duration, so one transit of each is a consistent pair
    first = lambda t: box((t - T_PER + P_PER / 2) % P_PER - P_PER / 2, 0.0, D_PER, 1500e-6)
    second = lambda t: box((t - T_C + P_C / 2) % P_C - P_C / 2, 0.0, D_C, 1200e-6)
    return _star(115, [1, 2], lambda t: first(t) * second(t), seed=12)


def test_mono_found(mono_star):
    c = search_star(mono_star)
    assert [x.kind for x in c] == ["mono"] and abs(c[0].t0 - T_MONO) < 0.05
    assert c[0].id == f"101-mono-{c[0].t0:.3f}"
    assert c[0].period is None and c[0].sde is None and c[0].snr >= config.TH["mono_candidate"]
    assert [e.sector for e in c[0].events] == [2]


def test_duo_and_aliases(duo_cands):
    duos = [x for x in duo_cands if x.kind == "duo"]
    assert len(duos) == 1
    d = duos[0]
    assert d.period == pytest.approx(81.3, abs=0.05) and not any(abs(a - 81.3 / 2) < 0.1 for a in d.aliases)
    assert d.aliases == sorted(d.aliases, reverse=True) and d.period == d.aliases[0]
    assert [e.sector for e in d.events] == [1, 4] and d.t0 == d.events[0].t0
    assert d.snr == pytest.approx(np.hypot(*[e.snr_d for e in d.events]))
    assert not [x for x in duo_cands if x.kind == "mono"]  # both events belong to the duo


def test_duo_across_windows(cross_window_star):
    # the two boxes come from windows 3.5 and 1.0, and their depths differ by more than the formal 2 sigma:
    # the DEPTH_SYS floor keeps them consistent (R30a)
    a, b = find_events(cross_window_star)
    assert a.window != b.window and abs(a.depth - b.depth) > 2 * np.hypot(a.depth / a.snr_d, b.depth / b.snr_d)
    (d,) = search_star(cross_window_star)
    assert d.kind == "duo" and d.events == [a, b] and d.period == pytest.approx(DT_DUO, abs=0.05)


def test_far_transit_is_not_testable(far_transit_star):
    # the sector 68 transit, 21 periods after sector 1, is too weak to be an event, and dT extrapolated 21 times
    # misses it by more than D/2: that prediction is too uncertain to rule dT out (R30c)
    a, b = find_events(far_transit_star)
    assert abs(a.t0 + 21 * (b.t0 - a.t0) - (T_DUO + 21 * P_FAR)) > 0.3 / 2
    (d,) = link_events(far_transit_star, [a, b])
    assert d.kind == "duo" and d.period == pytest.approx(P_FAR, abs=0.05)


def test_periodic_found(periodic_star):
    p = [x for x in search_star(periodic_star) if x.kind == "periodic"][0]
    assert abs(p.period - 3.7) / 3.7 < 0.01
    assert p.sde >= config.TH["sde"] and p.snr >= config.TH["periodic_snr"]
    assert len(p.events) >= config.TH["min_transits"]
    phase = (np.array([e.t0 for e in p.events]) - T_PER + P_PER / 2) % P_PER - P_PER / 2
    assert np.all(np.abs(phase) < D_PER)


def test_inverted_flux_quiet(inverted_star):
    assert search_star(inverted_star) == []


def test_strong_periodic_is_one_candidate(strong_periodic_star):
    # linking and the BLS find the same signal; no transit is left over as a duo or a mono. The transit at the
    # edge of sector 2's orbit gap has a long, off-centre best box and belongs to the signal by overlap (R32)
    c = search_star(strong_periodic_star)
    assert [x.kind for x in c] == ["periodic"] and abs(c[0].period - 3.7) / 3.7 < 0.01
    assert len(c[0].events) >= 20
    e = min(find_events(strong_periodic_star), key=lambda e: abs(e.t0 - 1367.2))
    assert abs(e.t0 - 1367.2) < 0.05 and e.dist_gap < e.duration and search._part_of(e, c[0])


def test_many_transit_signal_is_one_candidate(many_transit_star):
    # depths of 47 strong transits scatter beyond their formal sigma (R30a), and every transit of an accepted
    # link leaves the pool, so none links again at P or 2P (R30b)
    c = search_star(many_transit_star)
    assert [x.kind for x in c] == ["periodic"] and abs(c[0].period / P_HOT - 1) < 0.001
    ev = find_events(many_transit_star)
    longer = [replace(e, duration=1.4 * e.duration) for e in ev[10:13]]  # 3 transits, inconsistent in duration
    (p,) = link_events(many_transit_star, ev[:10] + longer + ev[13:])
    assert p.kind == "periodic" and not [e for e in p.events if e in longer]


def test_transits_of_two_periodic_signals_make_no_duo(two_signal_star):
    # a pair made of one transit of each signal has each event in a periodic candidate, so it is no duo (R33)
    linked = link_events(two_signal_star, find_events(two_signal_star))
    assert [x.kind for x in linked] == ["periodic", "periodic"]
    c = search_star(two_signal_star)
    assert [x.kind for x in c] == ["periodic", "periodic"]
    p = sorted(x.period for x in c)
    assert abs(p[0] / P_PER - 1) < 0.01 and abs(p[1] / P_C - 1) < 0.01


def test_search_star_drops_a_duo_across_two_periodic_candidates(mono_star, monkeypatch):
    # one event belongs to a linked candidate and the other to a BLS one, so only search_star's filter sees
    # that each belongs to a periodic candidate (R33)
    linked = Candidate(id="", tic=101, kind="periodic", events=[], period=3.7, aliases=[], t0=1326.6, duration=0.2,
                       depth=1e-3, snr=30.0, sde=None)
    bls = replace(linked, period=5.3, t0=1327.4, sde=12.0)
    a, b = _ev(1326.6 + 2 * 3.7, 1), _ev(1327.4 + 6 * 5.3, 2)
    duo = replace(linked, kind="duo", events=[a, b], period=b.t0 - a.t0, aliases=[b.t0 - a.t0], t0=a.t0)
    monkeypatch.setattr(search, "find_events", lambda star: [a, b])
    monkeypatch.setattr(search, "link_events", lambda star, events: [linked, duo])
    monkeypatch.setattr(search, "find_periodic", lambda star: [bls])
    assert [x.kind for x in search_star(mono_star)] == ["periodic", "periodic"]


def _ev(t0, sector, depth=1e-3):
    return Event(tic=101, t0=t0, duration=0.2, depth=depth, snr_d=20.0, snr_white=20.0, window=1.0,
                 sector=sector, n_in=144, dist_gap=1.0, dist_dump=np.inf)


def test_link_events(strong_periodic_star):
    ev = find_events(strong_periodic_star)  # one event per transit, with real dips at every predicted time
    (p,) = [c for c in link_events(strong_periodic_star, ev) if c.kind == "periodic"]
    assert abs(p.period - 3.7) / 3.7 < 0.01 and len(p.events) >= 20 and p.aliases == [] and p.sde is None
    assert abs((p.t0 - T_PER + P_PER / 2) % P_PER - P_PER / 2) < D_PER
    odd = replace(ev[5], depth=5 * ev[5].depth)  # a transit event with an inconsistent depth
    (q,) = [c for c in link_events(strong_periodic_star, ev[:5] + [odd] + ev[6:]) if c.kind == "periodic"]
    assert odd not in q.events and len(q.events) >= 20
    assert link_events(strong_periodic_star, ev[:2]) == []  # two events in one sector: neither periodic nor duo


def test_chance_links_rejected(mono_star):
    # consistent events at random times where the star has no dips: some short trial period links several of
    # them by chance, but its other predicted transits land on good data with no dip
    t = np.sort(np.random.default_rng(5).uniform(START[1] + 1, START[1] + 26, 12))
    assert link_events(mono_star, [_ev(x, 1) for x in t]) == []


def test_link_counts_distinct_epochs(gap_star):
    # b and c share one sector 68 epoch: P = dT links three events but only two epochs (R29b)
    a, b, c = _ev(T_GAP[0], 1), _ev(T_GAP[1], 68), _ev(T_GAP[1] + 0.05, 68)
    base = f"105-duo-{a.t0:.3f}"
    cands = link_events(gap_star, [a, b, c])
    assert [(x.kind, x.id, x.events) for x in cands] == [("duo", base, [a, b]), ("duo", base + "-2", [a, c])]


def test_duo_ids_share_event(duo_star):
    a, b = find_events(duo_star)  # the boxes in sectors 1 and 4
    c = replace(b, t0=1430.0)  # a consistent event later in sector 4: duos (a, b) and (a, c) share a
    duos = link_events(duo_star, [a, b, c])
    base = f"102-duo-{a.t0:.3f}"
    assert [(d.kind, d.id) for d in duos] == [("duo", base), ("duo", base + "-2")]
    assert [d.events for d in duos] == [[a, b], [a, c]] and [d.period for d in duos] == [d.aliases[0] for d in duos]


def test_duo_needs_its_own_dt(duo_star):
    a, _ = find_events(duo_star)
    b = replace(a, t0=a.t0 + 40.0, sector=2)  # b + 40 d lands on sector 4 data with no dip: dT is ruled out
    # every dT/n also predicts that time, so no alias survives and the pair is not a duo
    assert link_events(duo_star, [a, b]) == []


def test_weak_duo(weak_duo_star):
    # both events are below mono_trigger: only the event floor min(mono_trigger, duo_each) keeps them (R27a)
    ev = find_events(weak_duo_star)
    assert len(ev) == 2 and max(e.snr_d for e in ev) < config.TH["mono_trigger"]
    (d,) = search_star(weak_duo_star)
    assert d.kind == "duo" and d.events == ev


def test_duo_thresholds(weak_duo_star, monkeypatch):
    # made-up pairs 102.6 d apart at times with no dip; dT predicts no other time on data, so only duo_each and
    # duo_combined decide
    monkeypatch.setitem(config.TH, "duo_combined", 12.0)  # binds above duo_each; the tuned 9.8 never does
    def kinds(snr_a, snr_b):
        pair = [replace(_ev(START[1] + 3.0, 1), snr_d=snr_a), replace(_ev(START[4] + 20.0, 4), snr_d=snr_b)]
        return [c.kind for c in link_events(weak_duo_star, pair)]

    assert kinds(7.5, 7.5) == []  # hypot 10.6 < duo_combined
    assert kinds(9.0, 9.0) == ["duo"]
    assert kinds(6.9, 20.0) == []  # 6.9 < duo_each


def test_capped_duration_is_a_lower_bound(weak_duo_star):
    # a box at its window's longest grid duration may hold a longer transit: it agrees with any duration at least
    # as long (R30a); the same pairs as test_duo_thresholds, with (duration, window) set
    def kinds(a, b):
        pair = [replace(_ev(START[1] + 3.0, 1), duration=a[0], window=a[1]),
                replace(_ev(START[4] + 20.0, 4), duration=b[0], window=b[1])]
        return [c.kind for c in link_events(weak_duo_star, pair)]

    cap_1, cap_05 = config.durations(1.0)[-1], config.durations(0.5)[-1]
    assert kinds((cap_1, 1.0), (0.5, 3.5)) == ["duo"]  # 0.5 d is 54% longer than the window-1.0 cap
    assert kinds((cap_1, 3.5), (0.5, 3.5)) == []  # the same duration is not capped on window 3.5
    assert kinds((cap_1, 1.0), (0.2, 3.5)) == []  # a shorter box: the 20% test applies
    assert kinds((cap_1, 1.0), (cap_05, 0.5)) == ["duo"]  # two capped durations


def test_gap_duo_aliases(gap_star):
    # dT/n longest first, down to 2 D. With the +-D/2 rule (R30c) the survivors are the 91 of the nearest-box
    # rule plus dT/94 = 19.444 d: the box depths within D/2 of its one testable time reach the drop limit
    (d,) = link_events(gap_star, find_events(gap_star))
    a = np.array(d.aliases)
    assert d.kind == "duo" and d.period == d.aliases[0] == d.events[1].t0 - d.events[0].t0
    assert np.all(np.diff(a) < 0) and a[-1] >= 2 * d.duration and a.size == 92


def _count_bls(monkeypatch):
    calls, real = [], engine.bls
    monkeypatch.setattr(engine, "bls", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    return calls


def test_bls_second_signal_after_masking(two_planet_star, monkeypatch):
    calls = _count_bls(monkeypatch)
    monkeypatch.setattr(search, "MAX_SIGNALS", 4)  # so stopping after pass 3 can only come from its rejected peak
    periods = sorted(c.period for c in find_periodic(two_planet_star))
    assert len(periods) == 2 and abs(periods[0] / P_PER - 1) < 0.01 and abs(periods[1] / P_TWO - 1) < 0.01
    assert len(calls) == 3


def test_bls_stops_when_masking_leaves_too_few_cadences(periodic_star, monkeypatch):
    calls = _count_bls(monkeypatch)
    usable = np.sum(periodic_star.good & np.isfinite(periodic_star.flat_err[1.0]))
    monkeypatch.setattr(search, "MIN_CADENCES", int(0.97 * usable))  # masking the found transits removes ~6%
    assert len(find_periodic(periodic_star)) == 1 and len(calls) == 1


def test_bls_t0_on_data(long_period_star):
    # P 35 d and no transit in sector 1 after its start: the BLS transit_time falls in the missing sector 2, so
    # the candidate's t0 is its first covered predicted transit (R30e)
    (c,) = search_star(long_period_star)
    tg = long_period_star.time[long_period_star.good]
    assert c.kind == "periodic" and c.sde is not None and abs(c.period / P_BLS - 1) < 0.01
    assert c.t0 == c.events[0].t0 and np.min(np.abs(tg - c.t0)) < 0.5 * c.duration
    assert c.id == f"112-periodic-{c.t0:.3f}"


def test_long_dip_near_a_short_period_signal_is_a_mono(short_period_star):
    # a 0.5-d dip 0.20 d from a transit of the 0.08-d BLS signal is too long and too far off to be one of its
    # transits (R30d); its box is far from any gap, so the edge rule (R32) does not apply
    c = search_star(short_period_star)
    assert [x.kind for x in c] == ["periodic", "mono"]
    assert abs(c[0].period / P_SHORT - 1) < 0.01 and abs(c[1].t0 - T_LONG) < 0.05
    (e,) = c[1].events
    assert e.dist_gap >= e.duration


def test_membership():
    # an event belongs to a periodic candidate within 0.5 D_cand + sigma_t (0.1 D_cand) of a predicted mid-time,
    # when it lasts at most 2 D_cand (R30d); an event whose box reaches a gap needs only to overlap one (R32)
    cand = Candidate(id="", tic=1, kind="periodic", events=[], period=1.3, aliases=[], t0=1326.0, duration=0.08,
                     depth=6e-4, snr=10.0, sde=None)
    tol = 0.5 * 0.08 + 0.1 * 0.08

    def part(dt, d, dist_gap=1.0):
        return search._part_of(replace(_ev(1326.0 + 5 * 1.3 + dt, 1), duration=d, dist_gap=dist_gap), cand)

    assert part(0.9 * tol, 0.15) and part(-0.9 * tol, 0.08)
    assert not part(1.1 * tol, 0.08) and not part(-1.1 * tol, 0.08) and not part(0.0, 0.17)
    d = 2.7 * 0.08
    overlap = 0.5 * (d + 0.08)
    assert part(0.9 * overlap, d, dist_gap=0.5 * d) and not part(0.9 * overlap, d, dist_gap=d)
    assert not part(1.1 * overlap, d, dist_gap=0.5 * d)


def test_sparse_data_no_crash(mono_star):
    t, good = mono_star.time, mono_star.good
    few = replace(mono_star, good=good & (t < t[0] + 0.01))  # 8 cadences: no box can hold 10
    short = replace(mono_star, good=good & (np.abs(t - T_MONO) < 0.6))  # 1.2 d: too short for a period grid
    no_err = replace(mono_star, flat_err={w: np.full_like(e, np.nan) for w, e in mono_star.flat_err.items()})
    assert search_star(few) == [] and search_star(no_err) == []
    assert np.isnan(local_sigma(no_err, 1.0, T_MONO, 0.1))
    assert find_periodic(short) == [] and all(c.kind == "mono" for c in search_star(short))
    (duo,) = link_events(no_err, [_ev(1330.0, 1), _ev(1360.0, 2)])  # no usable cadences: nothing is ruled out
    assert duo.kind == "duo" and len(duo.aliases) == int(30.0 / (2 * 0.2))


def test_no_events_in_gaps(gap_star, monkeypatch):
    predicted, bls_max = [], []
    real_predicted, real_bls = search._predicted, engine.bls

    def predicted_spy(segments, t_ref, periods):  # every time the alias, link and BLS checks look at
        out = real_predicted(segments, t_ref, periods)
        predicted.append(out[2])
        return out

    def bls_spy(t, y, ivar, periods, *a, **kw):
        bls_max.append(float(np.max(periods)))
        return real_bls(t, y, ivar, periods, *a, **kw)

    monkeypatch.setattr(search, "_predicted", predicted_spy)
    monkeypatch.setattr(engine, "bls", bls_spy)
    cands = search_star(gap_star)

    t, s = gap_star.time[gap_star.good], gap_star.sector[gap_star.good]
    spans = [(t[s == k].min(), t[s == k].max()) for k in (1, 68)]
    assert spans[1][0] - spans[0][1] > 1700

    def in_data(x, tol):
        x = np.asarray(x)
        return np.any([(x >= a - tol) & (x <= b + tol) for a, b in spans], axis=0)

    assert "duo" in [c.kind for c in cands]  # so the alias check ran across the gap
    assert in_data([c.t0 for c in cands] + [e.t0 for c in cands for e in c.events], 1.0).all()
    times = np.concatenate(predicted)
    assert times.size > 1000 and in_data(times, 1e-6).all()
    assert bls_max and max(bls_max) <= config.P_MAX_D


def test_dump_distance(duo_star):
    ev = find_events(duo_star)
    on_dump = min(ev, key=lambda e: abs(e.t0 - T_DUO))
    clear = min(ev, key=lambda e: abs(e.t0 - T_DUO - DT_DUO))
    assert abs(on_dump.t0 - T_DUO) < 0.05 and on_dump.dist_dump < 0.01
    assert abs(clear.t0 - T_DUO - DT_DUO) < 0.05 and clear.dist_dump > 1


def test_local_sigma(mono_star):
    t0, d = START[1] + 5.0, 0.1
    near = local_sigma(mono_star, 1.0, t0, d)
    # R25a from its own box search: 1.4826 MAD of the depths at grid t0 with D <= |dt0| <= 3 d
    i, j = np.searchsorted(mono_star.time, [t0 - 3.0 - d, t0 + 3.0 + d])
    idx = i + np.flatnonzero(mono_star.good[i:j])
    res = engine.single_box_search(mono_star.time[idx], mono_star.flat[1.0][idx] - 1,
                                   mono_star.flat_err[1.0][idx] ** -2, [d])
    dt = np.abs(res["t0"] - t0)
    dep = res["depth"][(dt >= d) & (dt <= 3.0) & np.isfinite(res["depth"])]
    assert near == pytest.approx(1.4826 * np.median(np.abs(dep - np.median(dep))), rel=1e-9)
    assert 30e-6 < near < 40e-6  # 300 ppm per cadence over a 72-cadence box is about 35 ppm
    assert np.isnan(local_sigma(mono_star, 1.0, START[3] + 40.0, 0.1))  # no data within 3 d


def test_local_sigma_fallback(mono_star, monkeypatch):
    t0, d = START[1] + 5.0, 0.1
    # 149 cadences, but only 5 grid t0 with D <= |dt0| <= 3 d: fewer than LOCAL_MIN_DEPTHS (R27c)
    chunk = replace(mono_star, good=mono_star.good & (np.abs(mono_star.time - t0) < 0.103))
    assert np.isnan(local_sigma(chunk, 1.0, t0, d))
    # with local sigma NaN, find_events falls back to the global sigma_D
    monkeypatch.setattr(search, "local_sigma", lambda *a: np.nan)
    (e,) = find_events(mono_star)
    good, durs = mono_star.good, config.durations(e.window)
    res = engine.single_box_search(mono_star.time[good], mono_star.flat[e.window][good] - 1,
                                   mono_star.flat_err[e.window][good] ** -2, durs)
    assert e.snr_d == pytest.approx(e.depth / res["sigma_d"][np.searchsorted(durs, e.duration)], rel=1e-9)


def test_red_noise_and_sub_candidate_dips(red_noise_star, monkeypatch):
    # a 600 ppm dip inside 3 d of extra 1200 ppm noise is not an event: its local sigma decides (R25a). The
    # isolated dip clears mono_trigger but not mono_candidate: an event, not a mono
    monkeypatch.setitem(config.TH, "mono_candidate", 15.0)  # above the isolated dip's snr 11.7; the tuned 10.5 is not
    (e,) = find_events(red_noise_star)
    assert abs(e.t0 - T_ISO) < 0.05 and config.TH["mono_trigger"] <= e.snr_d < config.TH["mono_candidate"]
    assert search_star(red_noise_star) == []


def test_candidates_roundtrip(tmp_path, duo_cands):
    ev = Event(tic=7, t0=1410.5, duration=0.2, depth=1e-3, snr_d=12.5, snr_white=14.0, window=1.0, sector=4,
               n_in=140, dist_gap=0.75, dist_dump=float("inf"))
    ev2 = Event(tic=7, t0=1491.8, duration=0.22, depth=1.1e-3, snr_d=11.0, snr_white=13.0, window=2.5,
                sector=7, n_in=150, dist_gap=3.0, dist_dump=0.5)
    cands = [
        Candidate(id="7-mono-1410.500", tic=7, kind="mono", events=[ev], period=None, aliases=[], t0=1410.5,
                  duration=0.2, depth=1e-3, snr=12.5, sde=None),
        Candidate(id="7-duo-1410.500", tic=7, kind="duo", events=[ev, ev2], period=81.3, aliases=[81.3, 27.1],
                  t0=1410.5, duration=0.21, depth=1.05e-3, snr=16.7, sde=None),
        Candidate(id="7-periodic-1400.100", tic=7, kind="periodic", events=[ev, ev2], period=3.7, aliases=[],
                  t0=1400.1, duration=0.12, depth=8e-4, snr=20.0, sde=12.3),
    ]
    assert read_candidates(write_candidates(tmp_path / "run", cands)) == cands
    write_candidates(tmp_path / "real", duo_cands)  # numpy-derived values must serialise too
    assert read_candidates(tmp_path / "real") == duo_cands
    assert sorted(p.name for p in (tmp_path / "real").iterdir()) == ["candidates.jsonl"]


def test_merge_keeps_the_bls_sde_when_the_linked_candidate_wins():
    e = lambda t0: Event(1, t0, 0.1, 0.001, 9.0, 9.0, 1.0, 1, 50, 5.0, 5.0)
    bls = Candidate("b", 1, "periodic", [e(10.0), e(20.0), e(30.0)], 10.0, [], 10.0, 0.1, 0.001, 9.0, 12.5)
    linked = Candidate("l", 1, "periodic", [e(10.0), e(20.0), e(40.0)], 10.0, [], 10.0, 0.1, 0.001, 11.0, None)
    (m,) = search._merge([bls], [linked])
    assert m.id == "l" and m.sde == 12.5 and [x.t0 for x in m.events] == [10.0, 20.0, 30.0, 40.0]
