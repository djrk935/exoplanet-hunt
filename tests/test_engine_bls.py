import os
import platform
import subprocess
import sys

import numpy as np
import pytest
from astropy.timeseries import BoxLeastSquares

from exoplanets import _core, config, engine
from synth import box, make_time

KEYS = ["power", "depth", "depth_err", "duration", "transit_time", "depth_snr", "log_likelihood"]
PERIODS = np.geomspace(0.5, 20.0, 2000)
DURATIONS = config.durations(1.0)
P_TRUE = 3.7


def _star(seed):
    """3 sectors of 2-min cadences near 1.0 with uneven white noise and a P = 3.7 d, 800 ppm, 0.12 d box."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([make_time(1000.0 + 27.4 * s) for s in range(3)])
    sigma = 1e-3 * rng.uniform(0.7, 1.5, t.size)
    t0 = 1001.0 + rng.uniform(0, P_TRUE)
    y = box((t - t0 + P_TRUE / 2) % P_TRUE - P_TRUE / 2, 0.0, 0.12, 800e-6) + sigma * rng.standard_normal(t.size)
    return t, y, 1 / sigma**2


def _parity(t, y, ivar, periods):
    """Run astropy and _core.bls on the same data, assert parity, return both results."""
    dy = ivar**-0.5
    ref = BoxLeastSquares(t, y, dy).power(periods, DURATIONS, objective="likelihood", method="fast", oversample=10)
    out = _core.bls(t, y, 1.0 / dy**2, periods, DURATIONS, 10)  # the ivar astropy derives from dy (core.py)
    assert out.keys() == set(KEYS)
    for k in KEYS:
        assert out[k].dtype == np.float64
        np.testing.assert_allclose(out[k], ref[k], rtol=1e-8, err_msg=k)
    return ref, out


@pytest.mark.parametrize("seed", range(3))
def test_parity_with_astropy(seed):
    _parity(*_star(seed), PERIODS)


def test_parity_recovers_injected_period():
    ref, out = _parity(*_star(3), PERIODS)
    for power in (ref.power, out["power"]):
        assert abs(PERIODS[np.argmax(power)] / P_TRUE - 1) < 0.01


@pytest.mark.skipif((sys.platform, platform.machine()) != ("darwin", "arm64"),
                    reason="the port follows the macOS arm64 wheel's fused multiply-adds")
def test_bit_identical_to_astropy_wheel():
    # rtol 1e-8 cannot see the median shift or a lost fused multiply-add (last bits only); this can.
    t, y, ivar = (a[1:] for a in _star(4))
    assert t.size % 2 == 0  # the median then averages the two middle values
    ref, out = _parity(t, y, ivar, PERIODS)
    for k in KEYS:
        assert np.array_equal(out[k], ref[k]), k


def test_unsorted_input_matches_astropy():
    # BLS bins by phase, so t need not be sorted; each bin then sums in the shuffled order, as astropy's does
    t, y, ivar = _star(1)
    p = np.random.default_rng(9).permutation(t.size)
    _parity(t[p], y[p], ivar[p], PERIODS[::10])


def test_no_box_with_points_in_and_out():
    # one cadence: every box holds all of the weight or none of it, so no box is valid at any period
    t, y, ivar = np.array([1000.0]), np.array([1.0]), np.array([1.0])
    periods, durations = np.array([1.0, 2.0]), np.array([0.1])
    ref = BoxLeastSquares(t, y, ivar**-0.5).power(periods, durations, objective="likelihood", method="fast",
                                                  oversample=10)
    out = _core.bls(t, y, ivar, periods, durations, 10)
    assert np.all(ref.power == -np.inf)  # astropy leaves the other outputs uninitialised
    assert np.all(out["power"] == -np.inf) and np.all(out["log_likelihood"] == -np.inf)
    for k in ["depth", "depth_err", "duration", "transit_time", "depth_snr"]:
        assert np.all(np.isnan(out[k])), k


def _args(**kw):
    t = 1000.0 + np.arange(200) * config.T0_STEP_D
    return dict(t=t, y=np.ones(200), ivar=np.ones(200), periods=np.array([1.0, 2.0]),
                durations=np.array([0.04, 0.1]), oversample=10) | kw


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["t", "y", "ivar"])
def test_bls_rejects_nan(name, bad):
    a = _args()
    a[name][50] = bad
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        _core.bls(**a)


@pytest.mark.parametrize("v", [0.0, -1.0])
def test_rejects_nonpositive_ivar(v):
    a = _args()
    a["ivar"][7] = v
    with pytest.raises(ValueError, match="ivar must be positive"):
        _core.bls(**a)


PERIODS_MSG = "periods must be non-empty, finite and positive"
DURATIONS_MSG = "durations must be non-empty, finite and positive"
BAD = {
    "length-mismatch": (dict(y=np.ones(199)), "same length"),
    "empty": (dict(t=np.zeros(0), y=np.zeros(0), ivar=np.zeros(0)), "t must not be empty"),
    "no-periods": (dict(periods=np.zeros(0)), PERIODS_MSG),
    "nan-period": (dict(periods=np.array([1.0, np.nan])), PERIODS_MSG),
    "inf-period": (dict(periods=np.array([1.0, np.inf])), PERIODS_MSG),
    "zero-period": (dict(periods=np.array([1.0, 0.0])), PERIODS_MSG),
    "negative-period": (dict(periods=np.array([-1.0])), PERIODS_MSG),
    "no-durations": (dict(durations=np.zeros(0)), DURATIONS_MSG),
    "nan-duration": (dict(durations=np.array([0.04, np.nan])), DURATIONS_MSG),
    "inf-duration": (dict(durations=np.array([0.04, np.inf])), DURATIONS_MSG),
    "zero-duration": (dict(durations=np.array([0.04, 0.0])), DURATIONS_MSG),
    "negative-duration": (dict(durations=np.array([-0.04])), DURATIONS_MSG),
    "oversample-0": (dict(oversample=0), "oversample must be at least 1"),
    "oversample-negative": (dict(oversample=-3), "oversample must be at least 1"),
    "duration-equals-min-period": (dict(durations=np.array([0.04, 1.0])), r"max\(durations\)"),
    "duration-above-min-period": (dict(durations=np.array([0.04, 1.5])), r"max\(durations\)"),
    "huge-phase-grid": (dict(oversample=10**9), "bins"),
}


@pytest.mark.parametrize("kw, match", BAD.values(), ids=BAD.keys())
def test_rejects_bad_arguments(kw, match):
    with pytest.raises(ValueError, match=match):
        _core.bls(**_args(**kw))


_CHILD = """
import sys
import numpy as np
from exoplanets import _core
with np.load(sys.argv[1]) as d:
    out = _core.bls(d["t"], d["y"], d["ivar"], d["periods"], d["durations"], 10)
np.savez(sys.argv[2], **out)
"""


def test_thread_count_invariance(tmp_path):
    t, y, ivar = _star(2)
    np.savez(tmp_path / "in.npz", t=t, y=y, ivar=ivar, periods=PERIODS, durations=DURATIONS)
    outs = []
    for n in (1, 8):
        path = tmp_path / f"out{n}.npz"
        env = os.environ | {"RAYON_NUM_THREADS": str(n)}
        subprocess.run([sys.executable, "-c", _CHILD, tmp_path / "in.npz", path], env=env, check=True)
        with np.load(path) as f:
            outs.append(dict(f))
    assert outs[0].keys() == outs[1].keys() == set(KEYS)
    for k in KEYS:
        assert np.array_equal(outs[0][k], outs[1][k], equal_nan=True), k


def test_engine_drops_unusable_cadences():
    t, y, ivar = _star(3)
    keep = np.ones(t.size, bool)
    keep[5:11] = False
    t2, ivar2 = t.copy(), ivar.copy()
    y2 = np.ma.masked_array(y.copy(), mask=False)
    y2[5] = np.ma.masked
    y2[6] = np.nan
    t2[7] = np.nan
    ivar2[8], ivar2[9], ivar2[10] = 0.0, -1.0, np.inf
    periods = PERIODS[::20]
    out = engine.bls(t2, y2, ivar2, list(periods), list(DURATIONS))
    exp = _core.bls(t[keep], y[keep], ivar[keep], periods, DURATIONS, 10)
    assert out.keys() == exp.keys()
    for k in exp:
        assert np.array_equal(out[k], exp[k], equal_nan=True), k
