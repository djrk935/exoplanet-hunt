"""Search stage on synthetic stars built through prepare_star; each star is built once per module."""
import numpy as np
import pytest

from exoplanets import config, engine, search
from exoplanets.prepare import load_star, prepare_star
from exoplanets.search import (Candidate, Event, find_events, link_events, local_sigma, read_candidates,
                               search_star, write_candidates)
from synth import box, make_time, noisy_flux, write_sector_fits

LEVEL = 5000.0
START = {1: 1325.3, 2: 1353.2, 3: 1381.5, 4: 1410.9, 68: 3155.0}  # sector start times, BTJD
T_MONO = START[2] + 6.0
T_DUO, DT_DUO = START[1] + 8.0, 81.3  # second box in sector 4; t + DT/2 lands on sector 2 data
T_GAP = (START[1] + 9.0, START[68] + 7.0)
P_PER, T_PER, D_PER = 3.7, START[1] + 1.3, 0.12


def _star(tic, sectors, model=lambda t: 1.0, rel_noise=3e-4, seed=0, invert=False, dump_at=None):
    """Write SPOC-like sectors (flux mirrored about LEVEL if invert, a bit-32 cadence nearest dump_at),
    prepare them and load the star."""
    paths = []
    for s in sectors:
        t = make_time(START[s])
        f = noisy_flux(t, level=LEVEL, rel_noise=rel_noise, seed=seed + s) * model(t)
        if invert:
            f = 2 * LEVEL - f
        q = np.zeros(t.size, np.int32)
        if dump_at is not None and t[0] <= dump_at <= t[-1]:
            q[np.argmin(np.abs(t - dump_at))] = config.BIT_MOMENTUM_DUMP
        paths.append(write_sector_fits(config.DATA_DIR / "raw" / f"{tic}_{s}.fits", s, t, f,
                                       pdcsap_err=np.full(t.size, LEVEL * rel_noise), quality=q))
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
def gap_star():
    return _star(105, [1, 68], lambda t: box(t, T_GAP[0], 0.25, 2500e-6) * box(t, T_GAP[1], 0.25, 2500e-6))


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
    assert d.aliases == sorted(d.aliases, reverse=True) and d.aliases[0] == pytest.approx(d.period)
    assert [e.sector for e in d.events] == [1, 4] and d.t0 == d.events[0].t0
    assert d.snr == pytest.approx(np.hypot(*[e.snr_d for e in d.events]))
    assert not [x for x in duo_cands if x.kind == "mono"]  # both events belong to the duo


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
    # linking and the BLS find the same signal; no transit is left over as a duo or a mono
    c = search_star(strong_periodic_star)
    assert [x.kind for x in c] == ["periodic"] and abs(c[0].period - 3.7) / 3.7 < 0.01
    assert len(c[0].events) >= 20


def _ev(t0, sector, depth=1e-3):
    return Event(tic=101, t0=t0, duration=0.2, depth=depth, snr_d=20.0, snr_white=20.0, window=1.0,
                 sector=sector, n_in=144, dist_gap=1.0, dist_dump=np.inf)


def test_link_events(mono_star):
    on_p = [_ev(1330.0, 1), _ev(1340.02, 1), _ev(1359.98, 2)]  # epochs 0, 1 and 3 of P = 10 d
    odd = _ev(1350.0, 1, depth=5e-3)  # epoch 2, but its depth is inconsistent
    (p,) = link_events(mono_star, [odd] + on_p)
    assert p.kind == "periodic" and p.events == on_p and p.aliases == [] and p.sde is None
    assert p.period == pytest.approx(10.0, abs=0.02) and p.t0 == pytest.approx(1330.0, abs=0.02)
    assert link_events(mono_star, on_p[:2]) == []  # two events in one sector: neither periodic nor duo


def test_no_events_in_gaps(gap_star, monkeypatch):
    measured, bls_max = [], []
    real_measure, real_bls = search._measure, engine.bls

    def measure_spy(boxes, duration, times):
        measured.append(np.asarray(times, dtype=np.float64))
        return real_measure(boxes, duration, times)

    def bls_spy(t, y, ivar, periods, *a, **kw):
        bls_max.append(float(np.max(periods)))
        return real_bls(t, y, ivar, periods, *a, **kw)

    monkeypatch.setattr(search, "_measure", measure_spy)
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
    times = np.concatenate(measured)
    assert times.size > 1000 and in_data(times, 1e-6).all()
    assert bls_max and max(bls_max) <= config.P_MAX_D


def test_dump_distance(duo_star):
    ev = find_events(duo_star)
    on_dump = min(ev, key=lambda e: abs(e.t0 - T_DUO))
    clear = min(ev, key=lambda e: abs(e.t0 - T_DUO - DT_DUO))
    assert abs(on_dump.t0 - T_DUO) < 0.05 and on_dump.dist_dump < 0.01
    assert abs(clear.t0 - T_DUO - DT_DUO) < 0.05 and clear.dist_dump > 1


def test_local_sigma(mono_star):
    near = local_sigma(mono_star, 1.0, START[1] + 5.0, 0.1)
    assert 0 < near < 1e-4  # 300 ppm per cadence over a 72-cadence box is about 35 ppm
    assert np.isnan(local_sigma(mono_star, 1.0, START[3] + 40.0, 0.1))  # no data within 3 d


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
    write_candidates(tmp_path / "run", cands)
    assert read_candidates(tmp_path / "run") == cands
    write_candidates(tmp_path / "real", duo_cands)  # numpy-derived values must serialise too
    assert read_candidates(tmp_path / "real") == duo_cands
    assert sorted(p.name for p in (tmp_path / "real").iterdir()) == ["candidates.jsonl"]
