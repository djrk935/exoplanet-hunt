"""Brute-force numpy reference for the single-box search. Defines the semantics the Rust port must match.

Exact slice sums on purpose (no prefix sums): the port's cancellation error must show up in parity tests.
"""
import numpy as np


def box_sums(t, r, ivar, t0_grid, duration):
    """Sums over the window lo <= t_i < hi, lo = t0 - 0.5*D, hi = t0 + 0.5*D. Returns (a, b, n), all float64."""
    lo = t0_grid - 0.5 * duration
    hi = t0_grid + 0.5 * duration
    ii = np.searchsorted(t, lo, "left")
    jj = np.searchsorted(t, hi, "left")
    a = np.array([np.sum(ivar[i:j] * r[i:j]) for i, j in zip(ii, jj)], dtype=np.float64)
    b = np.array([np.sum(ivar[i:j]) for i, j in zip(ii, jj)], dtype=np.float64)
    return a, b, (jj - ii).astype(np.float64)


def single_box_reference(t, r, ivar, durations, t0_step, min_points):
    """Best box per t0 over durations by snr_d. t sorted, all arrays 1-D float64 and finite."""
    if np.any(np.diff(t) < 0):
        raise ValueError("t must be sorted ascending")
    k = int(np.floor((t[-1] - t[0]) / t0_step))
    t0 = t[0] + np.arange(k + 1) * t0_step
    nd = len(durations)
    depth, white, snr, n_in = (np.full((nd, t0.size), np.nan) for _ in range(4))
    sigma_d = np.full(nd, np.nan)
    for d, dur in enumerate(durations):
        a, b, n = box_sums(t, r, ivar, t0, dur)
        ok = n >= min_points
        if not ok.any():
            continue
        dep = -a[ok] / b[ok]
        sigma_d[d] = 1.4826 * np.median(np.abs(dep - np.median(dep)))
        depth[d, ok] = dep
        white[d, ok] = dep * np.sqrt(b[ok])
        n_in[d, ok] = n[ok]
        if np.isfinite(sigma_d[d]) and sigma_d[d] > 0:
            snr[d, ok] = dep / sigma_d[d]
    best = np.argmax(np.where(np.isnan(snr), -np.inf, snr), axis=0)  # first max: lowest duration index
    cols = np.arange(t0.size)
    miss = np.all(np.isnan(snr), axis=0)
    pick = lambda x: np.where(miss, np.nan, x[best, cols])
    return dict(t0=t0, depth=pick(depth), snr_white=pick(white), snr_d=pick(snr),
                duration=np.where(miss, np.nan, np.asarray(durations, dtype=np.float64)[best]),
                n_in=pick(n_in), sigma_d=sigma_d)
