import os
import subprocess
import sys

import numpy as np
import pytest

from exoplanets import _core, config, engine
from exoplanets.refsearch import single_box_reference
from synth import make_time

STEP = config.T0_STEP_D
MIN = 10
KEYS = ["depth", "snr_white", "snr_d", "duration", "n_in", "sigma_d"]


def _star(seed, n_sectors=3, days=8.0):
    """2-min sectors 1 d apart, with random gaps, uneven noise and two injected boxes."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([make_time(1000.0 + (days + 1) * s, days, gap_days=0.5) for s in range(n_sectors)])
    for c, w in zip(rng.uniform(t[0], t[-1], 4), rng.uniform(0.05, 0.6, 4)):
        t = t[np.abs(t - c) > w / 2]
    sigma = 1e-3 * rng.uniform(0.7, 1.5, t.size)
    r = sigma * rng.standard_normal(t.size)
    for c, w in zip(rng.uniform(t[0], t[-1], 2), rng.uniform(0.05, 0.5, 2)):
        r -= 3e-3 * (np.abs(t - c) <= w / 2)
    return t, r, 1 / sigma**2


def _parity(t, r, ivar, durations, step=STEP, min_points=MIN):
    """Run the reference and the Rust kernel, assert parity, return the Rust output."""
    ref = single_box_reference(t, r, ivar, durations, step, min_points)
    out = _core.single_box_search(t, r, ivar, durations, step, min_points)
    assert out.keys() == ref.keys()
    assert np.array_equal(out["t0"], ref["t0"])  # same f64 expression, same bits
    for k in KEYS:
        assert out[k].dtype == np.float64
        np.testing.assert_allclose(out[k], ref[k], rtol=1e-9, equal_nan=True, err_msg=k)
    return out


@pytest.mark.parametrize("seed", range(5))
def test_parity_with_reference(seed):
    t, r, ivar = _star(seed)
    out = _parity(t, r, ivar, config.durations(1.0))
    assert np.isfinite(out["snr_d"]).mean() > 0.5  # mostly valid t0, so parity is not vacuous


def test_parity_at_200k_points():
    # large prefix sums: a plain running sum loses the window sums' low digits here
    t, r, ivar = _star(7, n_sectors=11, days=26.4)
    assert t.size >= 200_000
    _parity(t, r, ivar, config.durations(3.5)[[0, 17, 35]])


def test_never_valid_duration_is_never_selected():
    t, r, ivar = _star(5)
    durations = np.array([0.001, 0.04, 0.2])  # 0.001 d holds at most one 2-min cadence
    out = _parity(t, r, ivar, durations)
    assert np.isnan(out["sigma_d"][0]) and np.all(np.isfinite(out["sigma_d"][1:]))
    assert np.any(np.isfinite(out["duration"])) and not np.any(out["duration"] == durations[0])


def test_mixed_validity_near_gap_edges():
    t, r, ivar = _star(6)
    durations = np.array([0.04, 0.1, 0.3])
    out = _parity(t, r, ivar, durations)
    t0 = out["t0"]
    n = np.array([np.searchsorted(t, t0 + 0.5 * d) - np.searchsorted(t, t0 - 0.5 * d) for d in durations])
    mixed = (n >= MIN).any(0) & (n < MIN).any(0)  # some durations valid at this t0, others not
    assert mixed.sum() > 100
    assert np.all(out["n_in"][mixed] >= MIN)


def test_duration_ties_go_to_lowest_index():
    # one point per day: both windows hold exactly the point at t0, so the durations tie bit for bit
    t = 1000.0 + np.arange(20.0)
    r = np.random.default_rng(4).standard_normal(20)
    for d in ([0.5, 0.9], [0.9, 0.5]):
        out = _parity(t, r, np.ones(20), np.array(d), step=1.0, min_points=1)
        assert np.all(out["duration"] == d[0])


def test_window_is_half_open():
    # integer times put the edges on cadences: [t0 - 1, t0 + 1) holds t0 - 1 and t0, never t0 + 1
    t = np.arange(20.0)
    r = np.random.default_rng(5).standard_normal(20)
    out = _parity(t, r, np.ones(20), np.array([2.0]), step=1.0, min_points=1)
    assert np.array_equal(out["n_in"], np.r_[1.0, np.full(19, 2.0)])


def _args(**kw):
    t = 1000.0 + np.arange(100) * STEP
    return dict(t=t, r=np.zeros(100), ivar=np.ones(100), durations=np.array([0.04, 0.1]),
                t0_step=STEP, min_points=MIN) | kw


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["t", "r", "ivar"])
def test_rejects_nan(name, bad):
    a = _args()
    a[name][50] = bad
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        _core.single_box_search(**a)


def test_rejects_unsorted():
    a = _args()
    with pytest.raises(ValueError, match="sorted"):
        _core.single_box_search(**a | dict(t=a["t"][::-1]))


@pytest.mark.parametrize("v", [0.0, -1.0])
def test_rejects_nonpositive_ivar(v):
    a = _args()
    a["ivar"][7] = v
    with pytest.raises(ValueError, match="ivar must be positive"):
        _core.single_box_search(**a)


DURATIONS_BAD = "durations must be non-empty, finite and positive"
STEP_BAD = "t0_step must be finite and positive"
BAD = {  # each case must trip its own check, not a later guard such as the 1e8 grid
    "length-mismatch": (dict(r=np.zeros(99)), "t, r and ivar must have the same length"),
    "empty": (dict(t=np.zeros(0), r=np.zeros(0), ivar=np.zeros(0)), "t must not be empty"),
    "no-durations": (dict(durations=np.zeros(0)), DURATIONS_BAD),
    "nan-duration": (dict(durations=np.array([0.04, np.nan])), DURATIONS_BAD),
    "inf-duration": (dict(durations=np.array([0.04, np.inf])), DURATIONS_BAD),
    "zero-duration": (dict(durations=np.array([0.04, 0.0])), DURATIONS_BAD),
    "negative-duration": (dict(durations=np.array([-0.04])), DURATIONS_BAD),
    "zero-step": (dict(t0_step=0.0), STEP_BAD),
    "negative-step": (dict(t0_step=-STEP), STEP_BAD),
    "nan-step": (dict(t0_step=np.nan), STEP_BAD),
    "inf-step": (dict(t0_step=np.inf), STEP_BAD),
    "huge-grid": (dict(t0_step=1e-12), "t0 grid over 1e8 points"),
    "min-points-0": (dict(min_points=0), "min_points must be at least 1"),
}


@pytest.mark.parametrize("kw, match", BAD.values(), ids=BAD.keys())
def test_rejects_bad_arguments(kw, match):
    with pytest.raises(ValueError, match=match):
        _core.single_box_search(**_args(**kw))


_CHILD = """
import sys
import numpy as np
from exoplanets import _core, config
with np.load(sys.argv[1]) as d:
    out = _core.single_box_search(d["t"], d["r"], d["ivar"], d["durations"], config.T0_STEP_D, 10)
np.savez(sys.argv[2], **out)
"""


def test_thread_count_invariance(tmp_path):
    t, r, ivar = _star(2)
    np.savez(tmp_path / "in.npz", t=t, r=r, ivar=ivar, durations=config.durations(3.5))
    outs = []
    for n in (1, 8):
        path = tmp_path / f"out{n}.npz"
        env = os.environ | {"RAYON_NUM_THREADS": str(n)}
        subprocess.run([sys.executable, "-c", _CHILD, tmp_path / "in.npz", path], env=env, check=True)
        with np.load(path) as f:
            outs.append(dict(f))
    assert outs[0].keys() == outs[1].keys() == {"t0", *KEYS}
    for k in outs[0]:
        assert np.array_equal(outs[0][k], outs[1][k], equal_nan=True), k


def test_engine_drops_unusable_cadences():
    t, r, ivar = _star(3)
    keep = np.ones(t.size, bool)
    keep[5:11] = False
    t2, ivar2 = t.copy(), ivar.copy()
    r2 = np.ma.masked_array(r.copy(), mask=False)
    r2[5] = np.ma.masked
    r2[6] = np.nan
    t2[7] = np.nan
    ivar2[8], ivar2[9], ivar2[10] = 0.0, -1.0, np.inf
    durations = config.durations(0.5)
    out = engine.single_box_search(t2, r2, ivar2, list(durations))
    exp = _core.single_box_search(t[keep], r[keep], ivar[keep], durations, config.T0_STEP_D, 10)
    assert out.keys() == exp.keys()
    for k in exp:
        assert np.array_equal(out[k], exp[k], equal_nan=True), k


def test_engine_does_not_sort():
    t, r, ivar = _star(3)
    with pytest.raises(ValueError, match="sorted"):
        engine.single_box_search(t[::-1], r, ivar, config.durations(0.5))
