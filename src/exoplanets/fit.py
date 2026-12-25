"""Transit and alternative-model fits for the vetting checks. The transit is the transitleastsquares limb-darkened
model, fitted by least squares; the box, the step and the flat line are fitted exactly by grid search. A fit runs
per cadence with the given errors, or on bins, where every model is averaged over each bin's cadences."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from transitleastsquares.transit_model import light_curve

from .search import LOCAL_MIN_DEPTHS

U_LD = (0.4804, 0.1867)  # quadratic limb darkening (R11)
RHO_PRIOR_FRAC = 0.3  # width of the stellar-density prior, as a fraction of rho*
P_NOM = 1000.0  # period (d) of the orbit model when the period is unknown
BIN_MIN_D, BIN_MAX_D, BINS_PER_T14 = 10 / 1440, 30 / 1440, 12  # bin width clip(T14/12, 10 min, 30 min)
R_EARTH_PER_R_SUN = 109.08
R_SUN_PER_AU = 215.03
DAYS_PER_YEAR = 365.25
MAD_SIGMA = 1.4826  # 1.4826 MAD estimates a gaussian sigma
# transit fit, x = (c0, k, beta, t0, T14) with b = beta (1 + k): bounds (t0 and T14 in units of the input
# duration D) and starts
C0_LO, C0_HI, K_MIN, BETA_MAX = 0.5, 1.5, 1e-3, 0.999
T0_HALF, T14_LO, T14_HI, T14_HI_P = 0.5, 0.25, 4.0, 0.45
BETA_STARTS, DEPTH_START_MIN, START_INSET = (0.1, 0.5, 0.9), 1e-5, 1e-9
# box grid: centre within +-0.6 D in 1-min steps, duration 0.3-2.5 D in 3% steps
BOX_HALF, BOX_STEP_D, BOX_DUR_LO, BOX_DUR_HI, BOX_RATIO = 0.6, 1 / 1440, 0.3, 2.5, 1.03
MID_HALF_T14, MID_MIN, MID_IN_MIN = 3.0, 10, 3  # mid-time fit: data within 3 T14, at least 10 cadences, 3 in transit
N_PARAMS = dict(transit=5, box=4, step=3, flat=1)


@dataclass
class Bins:
    """Cadences sorted by time (t, f), grouped into contiguous bins: per bin its first cadence, cadence count,
    centre, mean flux and error. Unbinned data has one cadence per bin."""
    t: np.ndarray
    f: np.ndarray
    idx: np.ndarray
    start: np.ndarray
    n: np.ndarray
    centre: np.ndarray
    y: np.ndarray
    err: np.ndarray


def bin_width(duration):
    return float(np.clip(duration / BINS_PER_T14, BIN_MIN_D, BIN_MAX_D))


def robust_sigma(x):
    """1.4826 MAD of x; NaN with fewer than LOCAL_MIN_DEPTHS values, or when it is not finite and positive."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < LOCAL_MIN_DEPTHS:
        return np.nan
    s = MAD_SIGMA * np.median(np.abs(x - np.median(x)))
    return float(s) if np.isfinite(s) and s > 0 else np.nan


def bin_data(t, f, t0, width, duration):
    """Bins of `width` with one centred on t0 (edges at t0 + (j +- 1/2) width), empty bins dropped. Bin j's error is
    s sqrt(n_med / n_j): s is the robust sigma of the means of the bins centred more than `duration` from t0, and
    n_med the median cadence count per bin."""
    o = np.argsort(t, kind="stable")
    t, f = t[o], f[o]
    j = np.rint((t - t0) / width).astype(np.int64)
    start = np.flatnonzero(np.diff(j, prepend=j[:1] - 1))
    n = np.diff(np.r_[start, t.size])
    if n.size == 0:
        return cadence_data(t, f, f)
    centre = t0 + j[start] * width
    y = np.add.reduceat(f, start) / n
    s = robust_sigma(y[np.abs(centre - t0) > duration])
    return Bins(t, f, np.repeat(np.arange(n.size), n), start, n, centre, y, s * np.sqrt(np.median(n) / n))


def cadence_data(t, f, err):
    o = np.argsort(t, kind="stable")
    i = np.arange(t.size)
    return Bins(t[o], f[o], i, i, np.ones(t.size, np.int64), t[o], f[o], err[o])


def _data(t, f, err, t0, duration, width):
    """The finite cadences, binned when width is given (err unused) and per cadence with err otherwise; None when
    too few for a transit fit or the errors are not finite and positive."""
    t, f = np.asarray(t, dtype=np.float64), np.asarray(f, dtype=np.float64)
    keep = np.isfinite(t) & np.isfinite(f)
    if width is None:
        err = np.asarray(err, dtype=np.float64)
        keep &= np.isfinite(err) & (err > 0)
        d = cadence_data(t[keep], f[keep], err[keep])
    else:
        d = bin_data(t[keep], f[keep], t0, width, duration)
    ok = d.y.size > N_PARAMS["transit"] and np.all(np.isfinite(d.err) & (d.err > 0))
    return d if ok else None


def _orbit(k, b, T14, P):
    """a/R* and inclination (deg) of the circular orbit of period P whose transit at impact b lasts T14."""
    a = np.hypot(np.sqrt((1 + k) ** 2 - b ** 2) / np.sin(np.pi * T14 / P), b)
    return a, np.degrees(np.arccos(b / a))


def fit_transit(t, f, err, t0, duration, rho_star=None, period=None, bin_width=None, k_max=1.0, T14_max=None):
    """Least-squares fit of c0 times the limb-darkened light curve of a circular orbit (P_NOM when period is None),
    from three impact-parameter starts. With rho_star and period, a gaussian prior pulls the implied stellar density
    towards rho_star. Returns k, b, t0, duration (the fitted T14), depth (1 - the unit light curve at t0), chi2
    (without the prior), bic = chi2 + 5 ln(points), ok and note; ok is False, with a note, when the data are unusable
    or no start converges to a finite result."""
    out = dict(k=np.nan, b=np.nan, t0=np.nan, duration=np.nan, depth=np.nan, chi2=np.inf, bic=np.inf, ok=False,
               note="")
    d = _data(t, f, err, t0, duration, bin_width)
    if d is None:
        return {**out, "note": "too few cadences"}
    P = P_NOM if period is None else float(period)
    D = float(duration)
    upper = min(T14_HI * D, T14_HI_P * P, np.inf if T14_max is None else float(T14_max))
    lower = T14_LO * D if upper >= T14_LO * D else 0.5 * upper
    if not (k_max > K_MIN and upper > 0):
        return {**out, "note": f"empty bounds (k_max {k_max:.3g}, T14 upper {upper:.3g})"}
    lb = np.array([C0_LO, K_MIN, 0.0, t0 - T0_HALF * D, lower])
    ub = np.array([C0_HI, k_max, BETA_MAX, t0 + T0_HALF * D, upper])
    reach = upper / 2 + (bin_width or 0.0)  # the light curve is 1 beyond T14/2 <= upper/2 of the transit
    prior = rho_star is not None and period is not None

    def model(x):
        """(model per bin, a/R*)"""
        c0, k, beta, tc, T14 = x
        a, inc = _orbit(k, beta * (1 + k), T14, P)
        i, j = np.searchsorted(d.t, [tc - reach, tc + reach])
        dip = 1 - light_curve(d.t[i:j], tc, P, k, a, inc, 0.0, 90.0, U_LD, "quadratic")
        return c0 * (1 - np.bincount(d.idx[i:j], weights=dip, minlength=d.y.size) / d.n), a

    def resid(x):
        m, a = model(x)
        r = (d.y - m) / d.err
        if prior:
            rho = (a / R_SUN_PER_AU) ** 3 * (DAYS_PER_YEAR / P) ** 2
            r = np.append(r, (rho - rho_star) / (RHO_PRIOR_FRAC * rho_star))
        return r

    dist = np.abs(d.t - t0)
    c0 = np.median(d.f[dist >= D]) if np.any(dist >= D) else np.median(d.f)
    d0 = 1 - np.mean(d.f[dist < D / 2]) / c0 if np.any(dist < D / 2) else 0.0
    best, notes = None, []
    for beta in BETA_STARTS:
        x0 = np.clip([c0, np.sqrt(max(d0, DEPTH_START_MIN)), beta, t0, D], lb + START_INSET, ub - START_INSET)
        try:
            res = least_squares(resid, x0, bounds=(lb, ub), method="trf", x_scale="jac")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError) as exc:
            # this start failed numerically; the others may still converge (a programming error raises)
            notes.append(f"{type(exc).__name__}: {exc}")
            continue
        if np.isfinite(res.cost) and (best is None or res.cost < best.cost):
            best = res
    if best is None:
        return {**out, "note": "every start failed" + (f": {notes[0]}" if notes else "")}
    c0, k, beta, tc, T14 = best.x
    m, a = model(best.x)
    chi2 = float(np.sum(((d.y - m) / d.err) ** 2))
    _, inc = _orbit(k, beta * (1 + k), T14, P)
    depth = 1 - light_curve(np.array([tc]), tc, P, k, a, inc, 0.0, 90.0, U_LD, "quadratic")[0]
    vals = dict(k=k, b=beta * (1 + k), t0=tc, duration=T14, depth=depth, chi2=chi2,
                bic=chi2 + N_PARAMS["transit"] * np.log(d.y.size))
    if not np.all(np.isfinite(list(vals.values()))):
        return {**out, "note": "fit not finite"}
    return {**{key: float(v) for key, v in vals.items()}, "ok": True, "note": ""}


def transit_model(t, k, b, t0, T14, period=None):
    """The unit light curve fit_transit fits (its model without c0), for a circular orbit of the given period
    (P_NOM when None)."""
    P = P_NOM if period is None else float(period)
    a, inc = _orbit(k, b, T14, P)
    return light_curve(np.asarray(t, dtype=np.float64), t0, P, k, a, inc, 0.0, 90.0, U_LD, "quadratic")


def fit_mid_time(t, f, err, t0, k, b, T14, period=None):
    """Mid-time of one transit with its shape held fixed: c0 * transit_model fitted by least squares to the cadences
    within 3 T14 of t0, tc within T14/2 of t0. Returns tc, tc_err (the covariance scaled by chi2 per degree of
    freedom when above 1), at_bound, ok and note; ok is False, with a note, on too few cadences or a failed fit."""
    out = dict(tc=np.nan, tc_err=np.nan, at_bound=False, ok=False, note="")
    t, f, err = (np.asarray(x, dtype=np.float64) for x in (t, f, err))
    keep = np.isfinite(t) & np.isfinite(f) & np.isfinite(err) & (err > 0) & (np.abs(t - t0) < MID_HALF_T14 * T14)
    t, f, err = t[keep], f[keep], err[keep]
    n_in = int(np.sum(np.abs(t - t0) < T14 / 2))
    if t.size < MID_MIN:
        return {**out, "note": f"too few cadences ({t.size} < {MID_MIN})"}
    if n_in < MID_IN_MIN:
        return {**out, "note": f"too few in-transit cadences ({n_in} < {MID_IN_MIN})"}
    dt = t - t0  # fitted as an offset from t0, which keeps the parameters well scaled

    def resid(x):
        return (f - x[0] * transit_model(dt, k, b, x[1], T14, period)) / err

    out_of = np.abs(dt) >= T14
    c0 = np.median(f[out_of]) if out_of.any() else np.median(f)
    lb, ub = np.array([C0_LO, -T14 / 2]), np.array([C0_HI, T14 / 2])
    try:
        res = least_squares(resid, np.clip([c0, 0.0], lb + START_INSET, ub - START_INSET), bounds=(lb, ub),
                            method="trf", x_scale="jac")
        C = np.linalg.pinv(res.jac.T @ res.jac)
        tc_err = float(np.sqrt(C[1, 1] * max(1.0, 2 * res.cost / (t.size - 2))))
        tc = float(t0 + res.x[1])
    except Exception as exc:
        return {**out, "note": f"{type(exc).__name__}: {exc}"}
    if not (np.isfinite(tc) and np.isfinite(tc_err)):
        return {**out, "note": "fit not finite"}
    return dict(tc=tc, tc_err=tc_err, at_bound=bool(res.active_mask[1] != 0), ok=True, note="")


def _solve(G, rhs, yy):
    """Weighted least squares at many grid points at once, from the normal matrices G and right-hand sides rhs:
    (chi2, parameters), NaN where G is singular."""
    det = np.linalg.det(G)
    ok = det > 1e-12 * np.prod(np.diagonal(G, axis1=1, axis2=2), axis=1)
    theta = np.full(rhs.shape, np.nan)
    if ok.any():
        theta[ok] = np.linalg.solve(G[ok], rhs[ok][..., None])[..., 0]
    return yy - np.einsum("ij,ij->i", theta, rhs), theta


def poly_base(d, t0, scale, degree):
    """A polynomial baseline as per-bin regressors: the mean of x**p over each bin's cadences, p = 0 .. degree, with
    x = (t - t0) / scale."""
    x = (d.t - t0) / scale
    return [np.bincount(d.idx, weights=x ** p, minlength=d.y.size) / d.n for p in range(degree + 1)]


def _base_chi2(d, base):
    """chi2 of the baseline regressors alone, by weighted least squares (flux about its median, as in _normal)."""
    w, y = d.err ** -2.0, d.y - np.median(d.y)
    X = np.stack(base, axis=1)
    rhs = X.T @ (w * y)
    return float(np.sum(w * y * y) - rhs @ np.linalg.solve(X.T @ (w[:, None] * X), rhs))


def _normal(d, base, extra, extra_sq, extra_y):
    """Normal matrices and right-hand sides of the baseline regressors (per-bin arrays) plus one extra regressor per
    grid point, given the extra's weighted sums over bins: extra(g) = sum_j g_j x_j, extra_sq = sum_j w_j x_j**2 and
    extra_y = sum_j w_j x_j y_j. Flux is taken about its median (chi2 is unchanged), which keeps the sums precise."""
    w = d.err ** -2.0
    y = d.y - np.median(d.y)
    p = len(base)
    G = np.empty((extra_sq.size, p + 1, p + 1))
    rhs = np.empty((extra_sq.size, p + 1))
    for a in range(p):
        for b in range(p):
            G[:, a, b] = np.sum(w * base[a] * base[b])
        G[:, a, p] = G[:, p, a] = extra(w * base[a])
        rhs[:, a] = np.sum(w * base[a] * y)
    G[:, p, p] = extra_sq
    rhs[:, p] = extra_y(w * y)
    return G, rhs, np.sum(w * y * y)


def box_chi2(d, t0, duration, base=None):
    """Smallest chi2 of a box (a depth >= 0, a centre within +-0.6 D of t0 and a duration of 0.3-2.5 D) on a baseline
    (a level, or the per-bin regressors base), averaged over each bin's cadences: an exact grid over centre (1-min
    steps) and duration (3% steps) with the linear parameters by weighted least squares at each point. A point whose
    depth comes out <= 0 takes depth 0, the baseline alone, so the result is always finite (R36)."""
    base = [np.ones(d.y.size)] if base is None else base
    floor = _base_chi2(d, base)
    m = int(BOX_HALF * duration / BOX_STEP_D)
    centres = t0 + BOX_STEP_D * np.arange(-m, m + 1)
    n_widths = int(np.log(BOX_DUR_HI / BOX_DUR_LO) / np.log(BOX_RATIO)) + 1
    widths = duration * BOX_DUR_LO * BOX_RATIO ** np.arange(n_widths)
    c, wd = (a.ravel() for a in np.meshgrid(centres, widths))
    lo, hi = np.searchsorted(d.t, c - wd / 2, "right"), np.searchsorted(d.t, c + wd / 2, "left")  # |t - c| < wd/2
    lo, hi = lo[hi > lo], hi[hi > lo]
    if lo.size == 0:
        return floor
    ja, jb = d.idx[lo], d.idx[hi - 1]
    # x_j, the fraction of bin j's cadences inside the box: 1 strictly between ja and jb, partial at both ends
    xa = np.where(ja == jb, hi - lo, d.start[ja] + d.n[ja] - lo) / d.n[ja]
    xb = np.where(ja == jb, 0.0, (hi - d.start[jb]) / d.n[jb])

    def over(g, power=1):
        cum = np.r_[0.0, np.cumsum(g)]
        return np.where(jb > ja, cum[jb] - cum[ja + 1], 0.0) + g[ja] * xa ** power + g[jb] * xb ** power

    G, rhs, yy = _normal(d, base, over, over(d.err ** -2.0, 2), over)
    chi2, theta = _solve(G, rhs, yy)
    # the box's coefficient is minus its depth; a positive-depth fit never beats the baseline-alone floor by less
    return float(min(np.min(chi2, where=theta[:, -1] < 0, initial=np.inf), floor))


def step_chi2(d, base=None, cuts=None):
    """Smallest chi2 of a step between consecutive bins on a baseline (a level, or the per-bin regressors base), so
    two levels by default; cuts holds the first bin after the step, every bin edge by default; inf when there is
    none."""
    base = [np.ones(d.y.size)] if base is None else base
    cuts = np.arange(1, d.y.size) if cuts is None else np.asarray(cuts, dtype=np.int64)
    if cuts.size == 0:
        return np.inf
    after = lambda g: np.cumsum(g[::-1])[::-1][cuts]  # sum over the bins j >= cut
    G, rhs, yy = _normal(d, base, after, after(d.err ** -2.0), after)
    chi2, _ = _solve(G, rhs, yy)
    return float(np.min(chi2, where=np.isfinite(chi2), initial=np.inf))


def flat_chi2(d):
    w, y = d.err ** -2.0, d.y - np.median(d.y)
    return float(np.sum(w * y * y) - np.sum(w * y) ** 2 / np.sum(w))


def fit_alternatives(t, f, err, t0, duration, bin_width=None, transit_fit=None, period=None):
    """BICs of the transit (transit_fit's when given, else a free fit at period), box, step and flat models on the
    same data, and n_bins: chi2_transit - chi2_box = BIC_transit - BIC_box - ln(n_bins). All inf on unusable data."""
    d = _data(t, f, err, t0, duration, bin_width)
    if d is None:
        return dict(transit=np.inf, box=np.inf, step=np.inf, flat=np.inf, n_bins=0.0)
    if transit_fit is None:
        transit_fit = fit_transit(t, f, err, t0, duration, period=period, bin_width=bin_width)
    ln_n = np.log(d.y.size)
    return dict(transit=float(transit_fit["bic"]), box=box_chi2(d, t0, duration) + N_PARAMS["box"] * ln_n,
                step=step_chi2(d) + N_PARAMS["step"] * ln_n, flat=flat_chi2(d) + N_PARAMS["flat"] * ln_n,
                n_bins=float(d.y.size))
