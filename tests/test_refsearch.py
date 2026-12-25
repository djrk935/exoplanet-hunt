import numpy as np
import pytest

from exoplanets import config
from exoplanets.refsearch import box_sums, single_box_reference
from synth import make_time

DUR = config.durations(1.0)
STEP = 2 / 1440
SIGMA = 1e-3
IVAR = 1 / SIGMA**2


def _data(seed, inject=False):
    t = make_time(1000.0)
    r = SIGMA * np.random.default_rng(seed).standard_normal(t.size)
    if inject:  # 6 h, 2000 ppm box at 1010.3
        r = r - 2e-3 * (np.abs(t - 1010.3) <= 0.125)
    return t, r, np.full(t.size, IVAR)


def _run(t, r, ivar, durations=DUR):
    return single_box_reference(t, r, ivar, durations, STEP, 10)


@pytest.fixture(scope="module")
def injected():
    t, r, ivar = _data(1, inject=True)
    return _run(t, r, ivar)


def test_box_sums_matches_brute_force():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    r = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ivar = np.array([1.0, 2.0, 1.0, 2.0, 1.0])
    # window [1, 3): half-open, includes t=1 and 2, excludes t=3
    a, b, n = box_sums(t, r, ivar, np.array([2.0, 10.0]), 2.0)
    assert a[0] == 2 * 2 + 3 and b[0] == 3 and n[0] == 2
    assert n[1] == 0 and a[1] == 0 and b[1] == 0
    assert n.dtype == np.float64


def test_recovers_injected_box(injected):
    out = injected
    i = np.nanargmax(out["snr_d"])
    assert abs(out["t0"][i] - 1010.3) < 0.02 and out["depth"][i] == pytest.approx(2e-3, rel=0.15)
    assert out["duration"][i] == pytest.approx(0.25, rel=0.25) and out["snr_d"][i] > 20


def test_t0_grid_is_exact_expression():
    t, r, ivar = _data(1)
    out = _run(t, r, ivar, DUR[:1])
    k = int(np.floor((t[-1] - t[0]) / STEP))
    assert np.array_equal(out["t0"], t[0] + np.arange(k + 1) * STEP)
    assert out["sigma_d"].shape == (1,)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pure_noise_snr_d_is_unit_scale(seed):
    t, r, ivar = _data(seed)
    s = _run(t, r, ivar)["snr_d"]
    assert 0.8 < 1.4826 * np.nanmedian(np.abs(s - np.nanmedian(s))) < 1.25


def test_single_duration_snr_d_has_unit_spread():
    t, r, ivar = _data(1)
    s = _run(t, r, ivar, DUR[5:6])["snr_d"]
    assert 1.4826 * np.nanmedian(np.abs(s - np.nanmedian(s))) == pytest.approx(1.0, rel=1e-9)


def test_min_points_gives_nan_in_gaps(injected):
    t, _, _ = _data(1)
    out = injected
    # the make_time gap is 1 d wide around 1013.5; its middle is far from any cadence
    deep = np.abs(out["t0"] - 1013.5) < 0.3
    assert deep.any()
    for k in ("depth", "snr_white", "snr_d", "duration", "n_in"):
        assert np.all(np.isnan(out[k][deep])), k
    ok = np.abs(out["t0"] - 1005.0) < 0.1
    assert np.all(np.isfinite(out["snr_d"][ok]))
    assert out["n_in"].dtype == np.float64


def test_rejects_unsorted():
    t, r, ivar = _data(1)
    t[[10, 11]] = t[[11, 10]]
    with pytest.raises(ValueError):
        _run(t, r, ivar)


def test_zero_sigma_gives_nan():
    t = make_time(1000.0, days=3.0, gap_days=0.0)
    out = _run(t, np.zeros(t.size), np.full(t.size, IVAR), DUR[:1])
    assert out["sigma_d"][0] == 0 and np.all(np.isnan(out["snr_d"]))


def test_best_duration_ties_go_to_lowest_index():
    # one point per day: both windows hold exactly the point at t0, so the two durations tie bit for bit
    t = 1000.0 + np.arange(20.0)
    r = np.random.default_rng(4).standard_normal(20)
    for d in ([0.5, 0.9], [0.9, 0.5]):
        out = single_box_reference(t, r, np.ones(20), np.array(d), 1.0, 1)
        assert np.all(out["duration"] == d[0])
