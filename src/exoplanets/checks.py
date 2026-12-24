"""Check stage: the nine vetting checks of a candidate on its prepared star, the verdict, and checks.jsonl. Depths
and fits use a per-candidate masked re-detrend (R18, R31); the rules follow the Task 9 rulings."""
import json
import os
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import wotan
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm

from . import config, fit
from .search import CADENCE_D, COVERAGE_MIN, GAP_MIN_D, LOCAL_HALF_D, LOCAL_MIN_DEPTHS

THRESH = config.TH  # the same dict, read at call time: the chk_ keys are the checks' thresholds
NAMES = ("gap_edge", "momentum_dump", "background", "shape", "size", "density", "centroid", "odd_even", "secondary")

# Definitional numbers; decision thresholds live in config.TH.
BIT_SAP_BAD = 2048  # SAP checks also mask this bit (bit 4096 is in VETTING_MASK)
MASK_T14 = 0.75  # the re-detrend leaves out |t - t_j| < 0.75 T14 about each transit
BASE_T14, NULL_SEP_T14 = 3.0, 2.0  # SAP baselines reach 3 T14 from a centre; null centres keep 2 T14 from transits
NULL_MIN = 20
MEDIAN_EFF = 1.2533  # the sigma of a median over that of a mean, used for N >= 3 transits
BKG_FLOOR = 1e-4  # floor of the null background sigma, as a fraction of the sector's median SAP_BKG
ARCSEC_PER_PX, CENTROID_FLOOR_ARCSEC = 21.11, 2.5
SHAPE_HALF_D = 5.0
STEP_T14, STEP_MIN_D = 3.0, 0.3  # the local step test reads |t - t_e| <= H = max(3 T14, 0.3 d)
STEP_BASE_DEGREE = 3  # its box and step share a cubic baseline in (t - t_e)/H (R36)
GUARD_K_MAX = 0.25
R_OVER_A_1D = 0.2375  # R*/a of a 1-d circular orbit about rho* = 1
CENTRAL_T14_D = 13 / 24  # the central transit of a 1-yr orbit about rho* = 1
P_COV_STEP_D = 30 / 86400
WIDTHS_T14 = (0.5, 1.0, 2.0)  # secondary box widths
PERIOD_MATCH = 0.01  # another periodic candidate within 1% of P, P/2 or 2P keeps its transits in the fold

_THRESHOLDS = dict(
    gap_edge="flag: an event within {chk_edge_t14:g} T14 of a gap or sector edge, or with under {chk_edge_coverage:g} "
             "of its in-transit cadences good (periodic: affected weight share >= {chk_edge_share:g}); fail: the same "
             "by distance alone, within {chk_edge_fail_t14:g} T14",
    momentum_dump="flag: a momentum dump within {chk_dump_t14:g} T14 of an event (periodic: affected weight share "
                  ">= {chk_edge_share:g})",
    background="flag: Z > {chk_bkg_sigma:g} and excess >= {chk_bkg_frac:g} of the flux deficit",
    shape="fail: local step dBIC < -{chk_shape_step_dbic:g}, or flat (periodic: or step) lowest BIC; flag: step "
          "lowest (mono, duo) or chi2_transit - chi2_box > {chk_shape_box_dchi2:g}",
    size="fail: Rp > {chk_size_rp_fail:g} R_earth or k + b > {chk_size_kb_fail:g} (free fit: guard dchi2 > "
         "{chk_size_dchi2:g}); flag: Rp >= {chk_size_rp_flag:g}, k + b > {chk_size_kb_flag:g} or CROWDSAP < "
         "{chk_size_crowd:g}",
    density="fail: D / P > {chk_density_max_duty:.3g} (periodic, duo), or T_circ / T14 < {chk_density_q:g} with guard "
            "dchi2 > {chk_density_dchi2:g}; flag: T_circ / T14 < "
            "{chk_density_q:g}, P_est < P / {chk_density_short:g} (mono: P_cov), giant host (mono)",
    centroid="flag: S > {chk_centroid_S:g} and offset > {chk_centroid_flag_arcsec:g} arcsec; fail: offset > "
             "{chk_centroid_fail_arcsec:g} arcsec",
    odd_even="flag: z > {chk_odd_even_z:g}; fail: z > {chk_odd_even_fail_z:g}",
    secondary="fail: an inconsistent dip deeper than {chk_sec_depth:g} delta_pri (fold z > {chk_sec_snr:g}; mono and "
              "duo elsewhere z >= {chk_sec_any_snr:g}); flag: a consistent dip, or A_g > {chk_sec_albedo:g}",
)


@dataclass
class CheckResult:
    name: str
    status: str  # 'pass', 'flag', 'fail' or 'skip'
    value: float | None
    threshold: str
    note: str


class _Skip(Exception):
    """A missing or unusable input: the check skips with this note."""


def _join(*parts):
    return "; ".join(p for p in parts if p)


def _vetting_good(star):
    return np.isfinite(star.flux) & ((star.quality & config.VETTING_MASK) == 0)


def _window(cand):
    """R31: the window of the candidate's highest-snr_d event, ties to the longer window."""
    return max(cand.events, key=lambda e: (e.snr_d, e.window)).window


def _sums(t, cum, c, half):
    """(sum, count) of a series over |t - c| < half for each centre c, from the series' cumulative sum cum (leading
    0) over the sorted times t."""
    lo, hi = np.searchsorted(t, c - half, "right"), np.searchsorted(t, c + half, "left")
    return cum[hi] - cum[lo], hi - lo


def _count(t, c, half):
    c = np.asarray(c, dtype=np.float64)
    return np.searchsorted(t, c + half, "left") - np.searchsorted(t, c - half, "right")


def _near(t, c, half):
    """Mask of the sorted times t with |t - c| < half for some centre c (half: one value or one per centre)."""
    c = np.atleast_1d(np.asarray(c, dtype=np.float64))
    lo, hi = np.searchsorted(t, c - half, "right"), np.searchsorted(t, c + half, "left")
    return np.cumsum(np.bincount(lo, minlength=t.size + 1) - np.bincount(hi, minlength=t.size + 1))[:-1] > 0


def _dist(x, points):
    """Distance from each x to the nearest of the points; inf when there are none."""
    p = np.sort(np.asarray(points, dtype=np.float64).ravel())
    x = np.asarray(x, dtype=np.float64)
    if p.size == 0:
        return np.full(x.shape, np.inf)
    i = np.searchsorted(p, x)
    return np.minimum(np.abs(x - p[np.maximum(i - 1, 0)]), np.abs(p[np.minimum(i, p.size - 1)] - x))


def _nearest(p, x):
    """Index of the nearest of the sorted points p to each x; ties go to the earlier point."""
    i = np.searchsorted(p, x).clip(0, p.size - 1)
    j = np.maximum(i - 1, 0)
    return np.where(np.abs(x - p[j]) <= np.abs(p[i] - x), j, i)


def _phase_dist(x, t0, period):
    """Distance from each x to the nearest t0 + k period."""
    return np.abs((x - t0 + period / 2) % period - period / 2)


def _dist_gap_edge(star, x):
    """Distance from each x to the nearest gap or sector edge, as search measures it (R27d): a gap is a stretch
    longer than GAP_MIN_D between consecutive good cadences (distance 0 inside one), and the first and last good
    cadences of each sector are its edges."""
    tg, sg = star.time[star.good], star.sector[star.good]
    big = np.flatnonzero(np.diff(tg) > GAP_MIN_D)
    edges = np.concatenate([tg[sg == s][[0, -1]] for s in np.unique(sg)])
    lo, hi = np.r_[tg[big], edges], np.r_[tg[big + 1], edges]
    o = np.argsort(lo, kind="stable")
    lo, hi = lo[o], np.maximum.accumulate(hi[o])
    x = np.asarray(x, dtype=np.float64)
    i = np.searchsorted(lo, x, "right")  # the intervals that start at or before x
    left = np.where(i > 0, np.maximum(x - hi[np.maximum(i - 1, 0)], 0.0), np.inf)
    right = np.where(i < lo.size, lo[np.minimum(i, lo.size - 1)] - x, np.inf)
    return np.minimum(left, right)


def _row_median(a):
    """Median of each row of a, ignoring NaN; NaN for a row without values."""
    if a.shape[1] == 0:
        return np.full(a.shape[0], np.nan)
    s = np.sort(a, axis=1)  # NaN sorts last
    n = np.sum(~np.isnan(a), axis=1)
    lo = np.take_along_axis(s, (np.maximum(n - 1, 0) // 2)[:, None], axis=1)[:, 0]
    hi = np.take_along_axis(s, np.minimum(n // 2, a.shape[1] - 1)[:, None], axis=1)[:, 0]
    return np.where(n > 0, (lo + hi) / 2, np.nan)


def _mad(x):
    return fit.MAD_SIGMA * float(np.median(np.abs(x - np.median(x))))


def _stellar(stellar, key):
    """A finite, positive stellar parameter, or None when it is missing, None, NaN or <= 0."""
    try:
        v = float((stellar or {}).get(key))
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def _z_corr(n):
    """The single-box z that keeps the family-wise false-alarm rate of a norm.sf(chk_sec_snr) test over n trials."""
    return float(norm.isf(-np.expm1(np.log1p(-norm.sf(THRESH["chk_sec_snr"])) / max(n, 1))))


def _transit_set(t, cand):
    """The D2 transits (section 1): the events of a mono or duo; for a periodic candidate every t0 + kP with a
    vetting-good cadence (times t) within T14/2."""
    if cand.kind != "periodic":
        return np.sort([e.t0 for e in cand.events])
    T, P = cand.duration, cand.period
    k = np.arange(np.ceil((t[0] - T / 2 - cand.t0) / P), np.floor((t[-1] + T / 2 - cand.t0) / P) + 1)
    tk = cand.t0 + k * P
    return tk[_count(t, tk, T / 2) > 0]


def redetrend(star, cand):
    """R18 as amended by R31 (section 1): one biweight over the star's vetting-good cadences, with the window of the
    candidate's strongest event, that leaves out |t - e.t0| < 0.75 max(D_e, T14) about every event and, for a
    periodic candidate, |t - t_k| < 0.75 T14 about every transit; the trend is interpolated across what it leaves
    out. Returns (t, f, err) at the vetting-good cadences."""
    vg = _vetting_good(star)
    t, flux = star.time[vg], star.flux[vg]
    T, w = cand.duration, _window(cand)
    out = _near(t, [e.t0 for e in cand.events], MASK_T14 * np.maximum([e.duration for e in cand.events], T))
    if cand.kind == "periodic":
        out |= _near(t, _transit_set(t, cand), MASK_T14 * T)
    _, trend = wotan.flatten(t[~out], flux[~out], method="biweight", window_length=w, break_tolerance=w / 2,
                             edge_cutoff=0, return_trend=True)
    fin = np.isfinite(trend)
    trend = np.interp(t, t[~out][fin], trend[fin])
    return t, flux / trend, star.flux_err[vg] / trend


def p_cov(t, use, t0, T14):
    """The smallest period >= P_MIN_D for which no t0 + kP (k != 0) lands on a covered mid-time (section 8), by an
    exact sweep over the period ranges that each covered stretch rules out; capped at max(t0 - t_first, t_last -
    t0), beyond which no other transit is in the data."""
    tu = np.asarray(t, dtype=np.float64)[use]
    # mid-times every 30 s within T14 of the data, in stretches split at data gaps longer than 2 T14
    br = np.flatnonzero(np.diff(tu) > 2 * T14)
    tau = np.concatenate([np.arange(a - T14, b + T14, P_COV_STEP_D) for a, b in zip(tu[np.r_[0, br + 1]],
                                                                                    tu[np.r_[br, tu.size - 1]])])
    covered = _count(tu, tau, T14 / 2) >= COVERAGE_MIN * T14 / CADENCE_D
    edge = np.diff(np.r_[0, covered.astype(np.int8), 0])
    c1, c2 = tau[np.flatnonzero(edge == 1)], tau[np.flatnonzero(edge == -1) - 1]  # covered intervals [c1, c2]
    k = np.arange(1, int(np.ceil((tu[-1] - tu[0]) / config.P_MIN_D)) + 1)[:, None]
    after, before = c2 > t0, c1 < t0
    lo = np.r_[(np.maximum(c1[after] - t0, 0) / k).ravel(), (np.maximum(t0 - c2[before], 0) / k).ravel()]
    hi = np.r_[((c2[after] - t0) / k).ravel(), ((t0 - c1[before]) / k).ravel()]
    keep = hi >= config.P_MIN_D
    o = np.argsort(lo[keep], kind="stable")
    lo, hi = lo[keep][o], hi[keep][o]
    reach = np.maximum.accumulate(np.r_[config.P_MIN_D, hi])  # [i]: ruled out from P_MIN_D up, before range i
    gap = np.flatnonzero(lo > reach[:-1])
    return float(min(reach[gap[0]] if gap.size else reach[-1], max(t0 - tu[0], tu[-1] - t0)))


class _Context:
    """One candidate's shared intermediates (section 12), each computed on first use, so that an exception while
    computing one reaches only the checks that need it."""

    def __init__(self, star, cand, stellar, others):
        self.star, self.cand, self.stellar, self.others = star, cand, stellar or {}, list(others)
        self._windows = {}

    @cached_property
    def T(self):
        return float(self.cand.duration)

    @cached_property
    def vg(self):
        return _vetting_good(self.star)

    @cached_property
    def tv(self):
        return self.star.time[self.vg]

    @cached_property
    def wp(self):
        return max(_window(self.cand), 3 * self.T)

    @cached_property
    def kappa(self):
        """The noise factor of a depth in a box the re-detrend left out (section 1)."""
        T, wp = self.T, self.wp
        return float(np.sqrt((1 + T * (wp - 2.25 * T) / (wp - 1.5 * T) ** 2) / (1 - T / wp - T ** 2 / (3 * wp ** 2))))

    @cached_property
    def transits(self):
        return _transit_set(self.tv, self.cand)

    @cached_property
    def usable(self):
        """Per D2 transit: its box |t - t_k| < T14/2 is covered."""
        return _count(self.tv, self.transits, self.T / 2) >= COVERAGE_MIN * self.T / CADENCE_D

    @cached_property
    def periods(self):
        """A duo's period list (section 1): its aliases, longest first, or [dT]."""
        return list(self.cand.aliases) or [float(self.transits[-1] - self.transits[0])]

    def sector_of(self, x):
        """star.sector at the vetting-good cadence nearest each x."""
        return self.star.sector[self.vg][_nearest(self.tv, x)]

    def crowd(self, sectors):
        """CROWDSAP of each sector, 1.0 when missing or not finite, and a note naming those sectors."""
        table = self.star.meta.get("crowdsap", {})
        raw = [table.get(int(s)) for s in sectors]
        bad = [v is None or not np.isfinite(v) for v in raw]
        note = f"CROWDSAP missing for sectors {sorted({int(s) for s, b in zip(sectors, bad) if b})}, taken as 1.0"
        return np.array([1.0 if b else float(v) for v, b in zip(raw, bad)]), (note if any(bad) else "")

    @cached_property
    def rd(self):
        return redetrend(self.star, self.cand)

    @cached_property
    def r(self):
        return self.rd[1] - 1

    @cached_property
    def cum_r(self):
        return np.r_[0.0, np.cumsum(self.r)]

    @cached_property
    def quiet(self):
        """Times and residuals at least T14 from every transit and event (red-noise sigma, step 1)."""
        t = self.rd[0]
        keep = ~_near(t, np.r_[self.transits, [e.t0 for e in self.cand.events]], self.T)
        return t[keep], self.r[keep]

    def windows(self, W):
        """Centres and means of the residual in the covered windows of width W stepped by W/4 (steps 2 and 3)."""
        if W not in self._windows:
            t, r = self.quiet
            n = int((t[-1] - t[0] - W) / (W / 4)) + 1 if t.size > 1 else 0
            c = (t[0] if t.size else 0.0) + W / 2 + W / 4 * np.arange(max(n, 0))
            s, cnt = _sums(t, np.r_[0.0, np.cumsum(r)], c, W / 2)
            ok = cnt >= COVERAGE_MIN * W / CADENCE_D
            self._windows[W] = c[ok], s[ok] / cnt[ok]
        return self._windows[W]

    def sigma(self, W):
        """The red-noise sigma at width W; NaN under the minimum-and-positivity rule."""
        return fit.robust_sigma(self.windows(W)[1])

    @cached_property
    def primary(self):
        """(delta_pri, sigma_pri, note) of section 1; raises _Skip without a depth, or without a dip."""
        c = self.cand
        tu = self.transits[self.usable]
        if tu.size:
            m = _near(self.rd[0], tu, self.T / 2)
            dp, note = float(-np.mean(self.r[m])), ""
            sp = self.kappa * self.sigma(self.T) * np.sqrt(self.T / CADENCE_D / m.sum())
        elif np.isfinite(c.depth) and c.depth > 0 and np.isfinite(c.snr) and c.snr > 0:
            dp, sp, note = float(c.depth), float(c.depth / c.snr), "no usable transit: the candidate's depth"
        else:
            raise _Skip("no usable transit")
        if not dp > 0:
            raise _Skip("no dip")
        return dp, sp, note

    @cached_property
    def B(self):
        return fit.bin_width(self.T)

    @cached_property
    def fit_period(self):
        return self.cand.period if self.cand.kind == "periodic" else None

    @cached_property
    def shape_data(self):
        """Section 5's data (dt, f, err): each cadence's time from its nearest D2 transit, within 5 d (periodic:
        within min(5 d, P/2))."""
        t, f, err = self.rd
        tr, c = self.transits, self.cand
        if tr.size == 0:
            return t[:0], f[:0], err[:0]
        dt = t - tr[_nearest(tr, t)]
        keep = np.abs(dt) <= (min(SHAPE_HALF_D, c.period / 2) if c.kind == "periodic" else SHAPE_HALF_D)
        return dt[keep], f[keep], err[keep]

    def refit(self, **kw):
        """A transit fit on section 5's data and bins, at the candidate's fit period: free unless rho_star is given;
        a guard refit changes only k_max or T14_max (section 6)."""
        dt, f, err = self.shape_data
        return fit.fit_transit(dt, f, err, 0.0, self.T, period=self.fit_period, bin_width=self.B, **kw)

    @cached_property
    def free_fit(self):
        return self.refit()

    @cached_property
    def rho(self):
        """rho* in solar units (section 8): the catalogue's rho, else mass / rad**3, else None."""
        rho = _stellar(self.stellar, "rho")
        if rho is None:
            m, r = _stellar(self.stellar, "mass"), _stellar(self.stellar, "rad")
            rho = m / r ** 3 if m and r else None
        return rho

    @cached_property
    def size_fit(self):
        """(fit, prior?) of section 7: the rho*-prior fit for a periodic candidate with a rho*, else the free fit."""
        if self.cand.kind == "periodic" and self.rho is not None:
            return self.refit(rho_star=self.rho), True
        return self.free_fit, False


def _affected(ctx, hit, what):
    """Section 3's status: monos and duos flag on any affected event; a periodic candidate flags when the affected
    events carry chk_edge_share of the snr_d**2 weight."""
    c = ctx.cand
    if c.kind != "periodic":
        return ("flag" if hit.any() else "pass"), float(hit.mean()), f"{int(hit.sum())} of {hit.size} events {what}"
    w = np.maximum([e.snr_d for e in c.events], 0.0) ** 2
    w = w if w.any() else np.ones(hit.size)
    share = float(w[hit].sum() / w.sum())
    epochs = np.rint((np.array([e.t0 for e in c.events])[hit] - c.t0) / c.period).astype(int).tolist()
    return ("flag" if share >= THRESH["chk_edge_share"] else "pass"), share, f"epochs {what}: {epochs}"


def _gap_edge(ctx):
    te, T = np.array([e.t0 for e in ctx.cand.events]), ctx.T
    dist = _dist_gap_edge(ctx.star, te)
    hit = ((dist < THRESH["chk_edge_t14"] * T)
           | (_count(ctx.tv, te, T / 2) < THRESH["chk_edge_coverage"] * T / CADENCE_D))
    status, value, note = _affected(ctx, hit, "near a gap or edge, or thinly covered")
    f = THRESH["chk_edge_fail_t14"]
    near, _, near_note = _affected(ctx, dist < f * T, f"within {f:g} T14 of a gap or edge")
    return ("fail", value, near_note) if near == "flag" else (status, value, note)


def _momentum_dump(ctx):
    st = ctx.star
    dumps = st.time[(st.quality & config.BIT_MOMENTUM_DUMP) != 0]
    hit = _count(dumps, [e.t0 for e in ctx.cand.events], THRESH["chk_dump_t14"] * ctx.T) > 0
    return _affected(ctx, hit, "near a momentum dump")


def _sap_frame(ctx, series):
    """The SAP-usable cadences (vetting-good, bit 2048 clear, every series finite): their times, sectors and series,
    and the transit-free mask, |t - t_j| >= T14 for every D2 transit."""
    st = ctx.star
    use = ctx.vg & ((st.quality & BIT_SAP_BAD) == 0)
    for x in series:
        use &= np.isfinite(x)
    t = st.time[use]
    return t, st.sector[use], [x[use] for x in series], ~_near(t, ctx.transits, ctx.T)


def _valid(t, free, c, T):
    """Centres whose in-window |t - c| < T14/2 holds half its expected cadences and each side of whose baseline
    (transit-free, T14 <= |t - c| <= 3 T14) a quarter of its 2 T14 / CADENCE_D (section 4)."""
    cf = np.r_[0, np.cumsum(free)]
    side = lambda a, b: cf[np.searchsorted(t, b, "right")] - cf[np.searchsorted(t, a, "left")]  # t in [a, b]
    need = 0.25 * 2 * T / CADENCE_D
    return ((_count(t, c, T / 2) >= 0.5 * T / CADENCE_D) & (side(c - BASE_T14 * T, c - T) >= need)
            & (side(c + T, c + BASE_T14 * T) >= need))


def _in_mean(t, x, c, T):
    s, n = _sums(t, np.r_[0.0, np.cumsum(x)], c, T / 2)
    return s / n


def _base_mean(t, free, x, c, T):
    cx, cf = np.r_[0.0, np.cumsum(np.where(free, x, 0.0))], np.r_[0, np.cumsum(free)]
    sides = ((c - BASE_T14 * T, c - T), (c + T, c + BASE_T14 * T))
    total = lambda cum: sum(cum[np.searchsorted(t, b, "right")] - cum[np.searchsorted(t, a, "left")] for a, b in sides)
    return total(cx) / total(cf)


def _base_median(t, free, x, c, T):
    lo, hi = np.searchsorted(t, c - BASE_T14 * T, "left"), np.searchsorted(t, c + BASE_T14 * T, "right")
    idx = lo[:, None] + np.arange(int((hi - lo).max(initial=0)))
    ok = idx < hi[:, None]
    idx = np.minimum(idx, t.size - 1)
    ok &= free[idx] & (np.abs(t[idx] - c[:, None]) >= T)
    return _row_median(np.where(ok, x[idx], np.nan))


def _null_centres(ctx, t, sec, free):
    """Each sector's grid of step T14/2 from its first to its last usable cadence, keeping the valid centres at least
    2 T14 from every D2 transit: (centres, their sectors)."""
    T = ctx.T
    grids = [(np.arange(t[sec == s][0], t[sec == s][-1], T / 2), s) for s in np.unique(sec)]
    c = np.concatenate([g for g, _ in grids])
    s = np.concatenate([np.full(g.size, k) for g, k in grids])
    ok = _valid(t, free, c, T) & (_dist(c, ctx.transits) >= NULL_SEP_T14 * T)
    return c[ok], s[ok]


def _null_scale(values, sectors, s):
    """1.4826 MAD of sector s's null values, or of every sector's when s has fewer than NULL_MIN."""
    v = values[sectors == s]
    if v.size < NULL_MIN:
        v = values
    if v.size < NULL_MIN:
        raise _Skip("too few null centres")
    return _mad(v)


def _background(ctx):
    dp, _, pnote = ctx.primary
    st, T = ctx.star, ctx.T
    t, sec, (sap, bkg), free = _sap_frame(ctx, (st.sap, st.sap_bkg))
    tr = ctx.transits[_valid(t, free, ctx.transits, T)]
    if tr.size == 0:
        raise _Skip("no transit with background coverage")
    nc, ns = _null_centres(ctx, t, sec, free)
    excess = lambda c: _in_mean(t, bkg, c, T) - _base_median(t, free, bkg, c, T)
    e_null, e = excess(nc), excess(tr)
    ts = ctx.sector_of(tr)
    scale = {s: max(_null_scale(e_null, ns, s), BKG_FLOOR * abs(float(np.median(bkg[sec == s]))))
             for s in np.unique(ts)}
    z = e / np.array([scale[s] for s in ts])
    crowd, note = ctx.crowd(ts)
    deficit = dp * crowd * _base_median(t, free, sap, tr, T)
    n = tr.size
    Z = float(np.median(z) * np.sqrt(n) / (1.0 if n <= 2 else MEDIAN_EFF))
    E, Dm = float(np.median(e)), float(np.median(deficit))
    flag = Z > THRESH["chk_bkg_sigma"] and E > 0 and E >= THRESH["chk_bkg_frac"] * Dm  # only an excess counts
    return ("flag" if flag else "pass"), E / Dm, _join(f"Z {Z:.2f}; excess {E:.3g} of a {Dm:.3g} e-/s deficit", note,
                                                       pnote)


def _step_dbic(ctx, te):
    """BIC_step - BIC_box of section 5's local step test about the event at te, on the normalised PDCSAP, with both
    models on a cubic baseline in (t - te)/H."""
    st, T, B = ctx.star, ctx.T, ctx.B
    H = max(STEP_T14 * T, STEP_MIN_D)
    m = ctx.vg & (np.abs(st.time - te) <= H)
    d = fit.bin_data(st.time[m], st.flux[m], te, B, T)
    sig = fit.robust_sigma(np.diff(d.y)) / np.sqrt(2)
    if not np.isfinite(sig):
        raise _Skip("too few cadences")
    d = replace(d, err=np.full(d.y.size, sig))
    base = fit.poly_base(d, te, H, STEP_BASE_DEGREE)
    cuts = 1 + np.flatnonzero(np.abs(d.centre[1:] - B / 2 - te) <= T)  # steps at bin edges within T14 of te
    ln_n = float(np.log(d.y.size))
    step = fit.step_chi2(d, base, cuts) + (fit.N_PARAMS["step"] + STEP_BASE_DEGREE) * ln_n  # 6 parameters
    return step - fit.box_chi2(d, te, T, base) - (fit.N_PARAMS["box"] + STEP_BASE_DEGREE) * ln_n  # 7 parameters


def _shape(ctx):
    c, T, th = ctx.cand, ctx.T, THRESH
    dbic = [] if c.kind == "periodic" else [_step_dbic(ctx, te) for te in ctx.transits]
    step_fail = any(x < -th["chk_shape_step_dbic"] for x in dbic)
    notes = [f"dBIC_e {', '.join(f'{x:.1f}' for x in dbic)}"] if dbic else []
    dt, f, err = ctx.shape_data
    e = fit.bin_data(dt, f, 0.0, ctx.B, T).err
    if e.size == 0 or not np.all(np.isfinite(e)):
        raise _Skip("too few cadences")
    free = ctx.free_fit
    bic = fit.fit_alternatives(dt, f, err, 0.0, T, bin_width=ctx.B, transit_fit=free, period=ctx.fit_period)
    n_bins = bic.pop("n_bins")
    notes.insert(0, "BIC " + ", ".join(f"{m} {v:.1f}" for m, v in bic.items()))
    dchi2 = bic["transit"] - bic["box"] - float(np.log(n_bins)) if free["ok"] else None
    lowest = min(bic, key=bic.get)
    if step_fail:
        status, why = "fail", "local step"
    elif not free["ok"]:
        status, why = "flag", f"fit failed: {free['note']}"
    elif lowest == "flat" or (lowest == "step" and c.kind == "periodic"):
        status, why = "fail", f"{lowest} lowest"
    elif lowest == "step":
        status, why = "flag", "step lowest"
    elif dchi2 > th["chk_shape_box_dchi2"]:
        status, why = "flag", "box preferred"
    else:
        status, why = "pass", ""
    return status, dchi2, _join(why, *notes)


def _guard(ctx, fitted, dchi2_min, **bound):
    """A guard refit of the free fit with one bound changed: fail when it raises chi2 by more than dchi2_min, else
    flag (sections 6-8)."""
    g = ctx.refit(**bound)
    if not g["ok"]:
        return "flag", f"guard refit failed: {g['note']}"
    dchi2 = g["chi2"] - fitted["chi2"]
    if dchi2 > dchi2_min:
        return "fail", f"guard dchi2 {dchi2:.1f}"
    return "flag", f"not significant: guard dchi2 {dchi2:.1f}"


def _size(ctx):
    th = THRESH
    fitted, prior = ctx.size_fit
    crowds, cnote = ctx.crowd(ctx.sector_of(ctx.transits))
    low_crowd = float(crowds.min(initial=np.inf)) < th["chk_size_crowd"]
    if not fitted["ok"]:
        return ("flag" if low_crowd else "skip"), None, _join(f"fit failed: {fitted['note']}", cnote)
    k, kb = fitted["k"], fitted["k"] + fitted["b"]
    rad = _stellar(ctx.stellar, "rad")
    rp = fit.R_EARTH_PER_R_SUN * k * rad if rad else None
    k_rp = th["chk_size_rp_fail"] / (fit.R_EARTH_PER_R_SUN * rad) if rad else np.inf
    rp_fail = rp is not None and rp > th["chk_size_rp_fail"]
    note = f"k {k:.3f}, b {fitted['b']:.2f}" + (" (rho* prior)" if prior else "")
    if rp_fail or kb > th["chk_size_kb_fail"]:
        if prior or (rp_fail and k_rp <= fit.K_MIN):
            status = "fail"
        else:
            status, gnote = _guard(ctx, fitted, th["chk_size_dchi2"], k_max=min(k_rp, GUARD_K_MAX))
            note = _join(note, gnote)
    elif kb > th["chk_size_kb_flag"] or (rp is not None and rp >= th["chk_size_rp_flag"]) or low_crowd:
        status = "flag"
    elif rad:
        status = "pass"
    else:
        status, note = "skip", "rad missing"
    return status, (rp if rad else kb), _join(note, cnote)


def _t_circ(P, rho):
    """The longest transit (d) of a circular orbit of period P about a star of density rho (LEO)."""
    return P / np.pi * np.arcsin(min(1.0, R_OVER_A_1D * rho ** (-1 / 3) * P ** (-2 / 3)))


def _density(ctx):
    th, c = THRESH, ctx.cand
    duty = c.duration / c.period if c.period else 0.0  # a mono has no period
    if duty > th["chk_density_max_duty"]:  # before any fit: no orbit holds a transit this long for its period
        return "fail", duty, f"D/P {duty:.3f} > {th['chk_density_max_duty']:.3g}"
    giant = c.kind == "mono" and str(ctx.stellar.get("lumclass")).strip().upper() == "GIANT"
    rho = ctx.rho
    if rho is None:
        if giant:
            return "flag", None, "giant host; rho* missing"
        raise _Skip("rho* missing")
    free = ctx.free_fit
    if not free["ok"]:
        if giant:
            return "flag", None, f"giant host; fit failed: {free['note']}"
        raise _Skip(f"fit failed: {free['note']}")
    k, b, T14 = free["k"], free["b"], free["duration"]
    p_est = fit.DAYS_PER_YEAR * rho * (T14 / CENTRAL_T14_D) ** 3 / ((1 + k) ** 2 - b ** 2) ** 1.5
    if c.kind == "mono":
        pc = p_cov(ctx.star.time, ctx.vg, c.t0, ctx.T)
        short = p_est < pc / th["chk_density_short"]
        return ("flag" if short or giant else "pass"), p_est / pc, _join(
            f"P_est {p_est:.3g} d, P_cov {pc:.3g} d", "giant host" if giant else "")
    periods = [c.period] if c.kind == "periodic" else ctx.periods
    t_circ = _t_circ(periods[0], rho)
    q = t_circ / T14
    status, note = "pass", f"T_circ / T14 {q:.2f}"
    if q < th["chk_density_q"]:
        status, gnote = _guard(ctx, free, th["chk_density_dchi2"], T14_max=t_circ / th["chk_density_q"])
        note = _join(note, gnote)
    if p_est < periods[-1] / th["chk_density_short"]:
        status, note = ("flag" if status == "pass" else status), _join(note, "transit short for the period")
    return status, q, _join(note, "P_est / P " + ", ".join(f"{p_est / p:.3g}" for p in periods))


def _centroid(ctx):
    dp, _, pnote = ctx.primary
    st, T = ctx.star, ctx.T
    t, sec, (_, _, m1, m2), free = _sap_frame(ctx, (st.sap, st.sap_bkg, st.mom_centr1, st.mom_centr2))
    tr = ctx.transits[_valid(t, free, ctx.transits, T)]
    if tr.size == 0:
        raise _Skip("no transit with centroid coverage")
    nc, ns = _null_centres(ctx, t, sec, free)
    shift = lambda c: np.stack([_in_mean(t, m, c, T) - _base_mean(t, free, m, c, T) for m in (m1, m2)])
    dc, dnull = shift(tr), shift(nc)
    ts = ctx.sector_of(tr)
    sectors = np.unique(ts)
    crowds, note = ctx.crowd(sectors)
    chi2, offsets, weights = 0.0, [], []
    for s, crowd in zip(sectors, crowds):
        on = ts == s
        n = int(on.sum())
        d = np.median(dc[:, on], axis=1)
        sig = (1.0 if n <= 2 else MEDIAN_EFF) * np.array([_null_scale(x, ns, s) for x in dnull]) / np.sqrt(n)
        scale = (1 / (dp * crowd) - 1) * ARCSEC_PER_PX  # arcsec per pixel of shift at this sector's SAP depth
        tot = np.hypot(sig, CENTROID_FLOOR_ARCSEC / scale)
        chi2 += float(np.sum((d / tot) ** 2))
        offsets.append(float(np.hypot(*d) * scale))
        weights.append(1 / (scale ** 2 * np.sum(tot ** 2)))
    S = max(0.0, float(norm.isf(max(chi2_dist.sf(chi2, 2 * sectors.size), 1e-300))))
    offset = float(np.average(offsets, weights=weights))
    status = "pass"
    if S > THRESH["chk_centroid_S"] and offset > THRESH["chk_centroid_flag_arcsec"]:
        status = "fail" if offset > THRESH["chk_centroid_fail_arcsec"] else "flag"
    per_sector = ", ".join(f"sector {s}: {o:.1f}" for s, o in zip(sectors, offsets))
    return status, offset, _join(f"S {S:.2f}; offsets {per_sector} arcsec", note, pnote)


def _odd_even(ctx):
    c, T = ctx.cand, ctx.T
    if c.kind == "mono":
        raise _Skip("mono: no pair")
    if c.kind == "periodic":
        tk = ctx.transits[ctx.usable]
        odd = np.rint((tk - c.t0) / c.period) % 2 == 1
        sides = (tk[odd], tk[~odd])
        if not (sides[0].size and sides[1].size):
            raise _Skip("no usable odd or even transit")
    elif not ctx.usable.all():
        raise _Skip("event box not covered")
    else:
        sides = (ctx.transits[:1], ctx.transits[1:])
    sig = ctx.sigma(T)
    if not np.isfinite(sig):
        raise _Skip("too few cadences")
    depth, err = [], []
    for side in sides:
        m = _near(ctx.rd[0], side, T / 2)
        d = float(-np.mean(ctx.r[m]))
        e = ctx.kappa * sig * np.sqrt(T / CADENCE_D / m.sum())
        depth.append(d)
        err.append(np.hypot(e, THRESH["chk_duo_depth_sys"] * d) if c.kind == "duo" else e)
    z = float(abs(depth[0] - depth[1]) / np.hypot(*err))
    status = "fail" if z > THRESH["chk_odd_even_fail_z"] else "flag" if z > THRESH["chk_odd_even_z"] else "pass"
    return status, z, f"depths {depth[0] * 1e6:.0f} and {depth[1] * 1e6:.0f} ppm"


def _others_cadences(ctx, t):
    """Cadences to drop before folding: |t - t_o| < D_o about other monos' and duos' events, and about other periodic
    candidates' transits unless their period is within 1% of P, P/2 or 2P."""
    P = ctx.cand.period
    drop = np.zeros(t.size, bool)
    for o in ctx.others:
        if o.kind != "periodic":
            drop |= _near(t, [e.t0 for e in o.events], np.array([e.duration for e in o.events]))
        elif not any(abs(o.period / p - 1) < PERIOD_MATCH for p in (P, P / 2, 2 * P)):
            drop |= _phase_dist(t, o.t0, o.period) < o.duration
    return drop


def _others_boxes(ctx, cen, W):
    """Boxes within D_j + W/2 of another periodic candidate's predicted transit; monos and duos never count."""
    out = np.zeros(cen.size, bool)
    for o in ctx.others:
        if o.kind == "periodic":
            out |= _phase_dist(cen, o.t0, o.period) < o.duration + W / 2
    return out


def _vetoed(ctx, cen, W):
    """Artefact vetoes: a box within W of a momentum dump, or within chk_edge_t14 T14 of a gap or sector edge."""
    st = ctx.star
    dumps = st.time[(st.quality & config.BIT_MOMENTUM_DUMP) != 0]
    return (_dist(cen, dumps) < W) | (_dist_gap_edge(st, cen) < THRESH["chk_edge_t14"] * ctx.T)


def _local_s(ctx, W, cen, n):
    """s of time-domain boxes (centres, cadence counts) with sigma_W = fmax(local, global); local comes from the
    red-noise windows within +-LOCAL_HALF_D of each box, NaN (so global) under the minimum-and-positivity rule."""
    wc, wm = ctx.windows(W)
    lo, hi = np.searchsorted(wc, cen - LOCAL_HALF_D, "left"), np.searchsorted(wc, cen + LOCAL_HALF_D, "right")
    idx = lo[:, None] + np.arange(int((hi - lo).max(initial=0)))
    ok = idx < hi[:, None]
    vals = np.where(ok, wm[np.minimum(idx, wm.size - 1)], np.nan)
    local = fit.MAD_SIGMA * _row_median(np.abs(vals - _row_median(vals)[:, None]))
    local = np.where((ok.sum(axis=1) >= LOCAL_MIN_DEPTHS) & (local > 0), local, np.nan)
    return np.fmax(local, ctx.sigma(W)) * np.sqrt(W / CADENCE_D / n)


def _reference(ref, cen, W, T, ref_s):
    """(d, s) of the width-T14 box with the highest z among ref's boxes (centres, depths) that overlap each box
    (cen, W), NaN where none does; ref_s(indices) gives those boxes' sigma."""
    rc, rd = ref
    lo, hi = np.searchsorted(rc, cen - (T + W) / 2, "right"), np.searchsorted(rc, cen + (T + W) / 2, "left")
    nan = np.full(cen.size, np.nan)
    width = int((hi - lo).max(initial=0))
    if width == 0:
        return nan, nan
    idx = lo[:, None] + np.arange(width)
    ok = idx < hi[:, None]
    idx = np.minimum(idx, rc.size - 1)
    s = np.full(rc.size, np.nan)
    need = np.unique(idx[ok])
    s[need] = ref_s(need)
    z = np.where(ok, rd[idx] / s[idx], -np.inf)
    best = idx[np.arange(cen.size), np.argmax(z, axis=1)]
    has = ok.any(axis=1)
    return np.where(has, rd[best], nan), np.where(has, s[best], nan)


def _judge(dips, ref, W, T, cmp, where, ref_s):
    """Findings for the significant dips (centres, d, s) of one scan at width W: a consistent dip flags, and an
    inconsistent one deeper than chk_sec_depth delta_pri fails. Consistency is judged on the width-T14 reference box
    (section 11), or on the dip itself where no reference box overlaps it."""
    cen, d, s = dips
    if cen.size == 0:
        return []
    dp, corr, consistent = cmp
    dref, sref = _reference(ref, cen, W, T, ref_s)
    own = ~np.isfinite(dref)
    cons = consistent(np.where(own, d, dref), np.where(own, s, sref))
    ratio = d / corr / dp
    deep = ratio > THRESH["chk_sec_depth"]
    out = []
    for status, sel, what in (("flag", cons, "consistent with the primary"), ("fail", ~cons & deep, "an eclipse"),
                              ("", ~cons & ~deep, "")):
        if sel.any():
            j = np.flatnonzero(sel)[np.argmax(ratio[sel])]
            note = f"{where} dip ({W / T:g} T14) at {cen[j]:.3f}, {ratio[j]:.2f} of the primary: {what}" if what else ""
            out.append((status, float(ratio[j]), note))
    return out


def _loo_z(fold, t0, P, cen, W, sigma):
    """z of each folded box at phases cen with the epoch that contributes the most depth left out; -inf when the rest
    holds fewer than W / CADENCE_D cadences."""
    ph, rr, tt = fold
    lo, hi = np.searchsorted(ph, cen - W / 2, "right"), np.searchsorted(ph, cen + W / 2, "left")
    n = hi - lo
    owner = np.repeat(np.arange(cen.size), n)
    pos = np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())
    epoch = np.floor((tt[pos] - t0) / P).astype(np.int64)
    span = int(epoch.max() - epoch.min()) + 1
    group, inv = np.unique(owner * span + epoch - epoch.min(), return_inverse=True)
    gsum, gcnt, gown = np.bincount(inv, weights=rr[pos]), np.bincount(inv), group // span
    order = np.lexsort((gsum, gown))  # per box, its most negative epoch sum (the largest deficit) first
    first = order[np.r_[True, gown[order][1:] != gown[order][:-1]]]
    rest_n = n - gcnt[first]
    rest_s = np.bincount(owner, weights=rr[pos], minlength=cen.size) - gsum[first]
    m = np.maximum(rest_n, 1)
    return np.where(rest_n >= W / CADENCE_D, -rest_s / m / (sigma * np.sqrt(W / CADENCE_D / m)), -np.inf)


def _sec_fold(ctx, widths, sig, cmp):
    """Section 11, periodic: the fold's phase-0.5 box (single trial, with the albedo) and, elsewhere in phase, the
    trials-corrected boxes that survive leaving out their deepest epoch. Returns (findings, any box allowed)."""
    c, T, th = ctx.cand, ctx.T, THRESH
    dp, corr, consistent = cmp
    P = c.period
    t, r = ctx.rd[0], ctx.r
    keep = ~_others_cadences(ctx, t)
    phi = (t[keep] - c.t0) % P
    o = np.argsort(phi, kind="stable")
    fold = phi[o], r[keep][o], t[keep][o]
    cum = np.r_[0.0, np.cumsum(fold[1])]

    def boxes(cen, W):
        """(d, s) of the folded boxes at phases cen; NaN where they hold fewer than W / CADENCE_D cadences."""
        S, n = _sums(fold[0], cum, cen, W / 2)
        m = np.maximum(n, 1)
        full = n >= W / CADENCE_D
        return np.where(full, -S / m, np.nan), np.where(full, sig[W] * np.sqrt(W / CADENCE_D / m), np.nan)

    half = {}
    for W in widths:
        if P / 2 >= T + W / 2:  # the exclusion rule at phase 0.5
            d, s = boxes(np.array([P / 2]), W)
            if np.isfinite(d[0]):
                half[W] = (d[0], s[0])
    hits = {W: v for W, v in half.items() if v[0] / v[1] > th["chk_sec_snr"]}
    found, a_g, why = [], None, "no significant phase-0.5 dip"
    if hits:
        size = ctx.size_fit[0]
        if ctx.rho is None:
            why = "rho* missing"
        elif not size["ok"]:
            why = f"size fit failed: {size['note']}"
        else:
            d_best = max(hits.values(), key=lambda v: v[0] / v[1])[0]
            a_rs = fit.R_SUN_PER_AU * ctx.rho ** (1 / 3) * (P / fit.DAYS_PER_YEAR) ** (2 / 3)
            a_g = d_best / corr * a_rs ** 2 / size["k"] ** 2
    dref, sref = half.get(T, (np.nan, np.nan))
    for W, (d, s) in hits.items():
        ratio = d / corr / dp
        label = f"phase-0.5 dip ({W / T:g} T14), {ratio:.2f} of the primary"
        if consistent(d if np.isnan(dref) else dref, s if np.isnan(sref) else sref):
            found.append(("flag", ratio, f"{label}: consistent with the primary"))
        elif ratio > th["chk_sec_depth"]:
            if a_g is not None and a_g <= th["chk_sec_albedo_thermal"]:
                found.append(("flag", ratio, f"{label}: secondary within thermal and reflected-light range"))
            else:
                found.append(("fail", ratio, f"{label}: a secondary eclipse"))
        else:
            found.append(("", ratio, ""))
    if a_g is None:
        found.append(("", None, f"albedo not evaluated: {why}"))
    elif a_g > th["chk_sec_albedo"]:
        found.append(("flag", None, f"A_g {a_g:.2f} > {th['chk_sec_albedo']:g}"))
    grid = np.arange(0.0, P, T / 4)
    scans = {}
    for W in widths:
        cen = grid[(np.minimum(grid, P - grid) >= T + W / 2) & (np.abs(grid - P / 2) >= T / 2 + W / 2)]
        d, s = boxes(cen, W)
        ok = np.isfinite(d)
        scans[W] = cen[ok], d[ok], s[ok]
    z_corr = _z_corr(3 * P / T)
    for W, (cen, d, s) in scans.items():
        hit = np.flatnonzero(d / s > z_corr)
        if hit.size:
            hit = hit[_loo_z(fold, c.t0, P, cen[hit], W, sig[W]) > th["chk_sec_snr"]]
        found += _judge((cen[hit], d[hit], s[hit]), scans[T][:2], W, T, cmp, "fold", lambda i: scans[T][2][i])
    return found, bool(half) or any(v[0].size for v in scans.values())


def _time_boxes(ctx, W):
    """Section 11's mono and duo boxes of width W on each sector's grid of step W/4: covered, clear of the events,
    of other periodic candidates' transits and of artefacts. Returns centres, depths and cadence counts."""
    t, sec = ctx.rd[0], ctx.star.sector[ctx.vg]
    cen = np.concatenate([np.arange(t[sec == s][0], t[sec == s][-1], W / 4) for s in np.unique(sec)])
    S, n = _sums(t, ctx.cum_r, cen, W / 2)
    ok = (n >= COVERAGE_MIN * W / CADENCE_D) & (_dist(cen, ctx.transits) >= ctx.T + W / 2)
    ok &= ~_others_boxes(ctx, cen, W) & ~_vetoed(ctx, cen, W)
    return cen[ok], -S[ok] / n[ok], n[ok]


def _sec_elsewhere(ctx, widths, sig, cmp):
    """Section 11, mono and duo elsewhere: dips with z >= chk_sec_any_snr under sigma_W = fmax(local, global)."""
    T, th = ctx.T, THRESH["chk_sec_any_snr"]
    scans = {W: _time_boxes(ctx, W) for W in widths}
    found = []
    for W, (cen, d, n) in scans.items():
        hit = np.flatnonzero(d / (sig[W] * np.sqrt(W / CADENCE_D / n)) >= th)  # the local sigma only lowers z
        s = _local_s(ctx, W, cen[hit], n[hit])
        sel = d[hit] / s >= th
        cT, dT, nT = scans[T]
        found += _judge((cen[hit][sel], d[hit][sel], s[sel]), (cT, dT), W, T, cmp, "elsewhere",
                        lambda i: _local_s(ctx, T, cT[i], nT[i]))
    return found, any(v[0].size for v in scans.values())


def _comb(t_ref, periods, segments):
    """(index, time) of every t_ref[i] + k periods[i] inside one of the (first, last) segments."""
    out = []
    for a, b in segments:
        lo = np.ceil((a - t_ref) / periods)
        n = np.maximum(np.floor((b - t_ref) / periods) - lo + 1, 0).astype(np.int64)
        i = np.repeat(np.arange(periods.size), n)
        k = lo[i] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        out.append((i, t_ref[i] + k * periods[i]))
    return np.concatenate([i for i, _ in out]), np.concatenate([x for _, x in out])


def _sec_duo(ctx, widths, sig, cmp):
    """Section 11, duo: for each period of its list, the phase-0.5 boxes t1 + (k + 1/2) P_n pooled at each width.
    Fails when every period is EB-like; flags a trials-corrected dip at any period."""
    T, th = ctx.T, THRESH
    dp, corr, consistent = cmp
    periods = np.array(ctx.periods, dtype=np.float64)
    t, sec = ctx.rd[0], ctx.star.sector[ctx.vg]
    segments = [(t[sec == s][0], t[sec == s][-1]) for s in np.unique(sec)]
    i, cen = _comb(ctx.transits[0] + periods / 2, periods, segments)
    pooled, testable = {}, np.zeros(periods.size, bool)
    for W in widths:
        S, n = _sums(t, ctx.cum_r, cen, W / 2)
        ok = ((periods[i] / 2 >= T + W / 2) & (_dist(cen, ctx.transits) >= T + W / 2)
              & (n >= COVERAGE_MIN * W / CADENCE_D) & ~_others_boxes(ctx, cen, W) & ~_vetoed(ctx, cen, W))
        s_n = np.bincount(i[ok], weights=S[ok], minlength=periods.size)
        n_n = np.bincount(i[ok], weights=n[ok], minlength=periods.size)
        testable |= n_n > 0
        m = np.maximum(n_n, 1)
        pooled[W] = (np.where(n_n > 0, -s_n / m, np.nan),
                     np.where(n_n > 0, sig[W] * np.sqrt(W / CADENCE_D / m), np.nan))
    n_test = int(testable.sum())
    z_corr = _z_corr(3 * n_test) if n_test else np.inf
    dT, sT = pooled[T]
    eb = np.zeros(periods.size, bool)
    found, eb_ratio = [], []
    for W, (d, s) in pooled.items():
        z, ratio = d / s, d / corr / dp
        deep = ratio > th["chk_sec_depth"]
        cons = consistent(np.where(np.isnan(dT), d, dT), np.where(np.isnan(sT), s, sT))
        eb_w = ~cons & (z > th["chk_sec_snr"]) & deep
        eb |= eb_w
        eb_ratio += ratio[eb_w].tolist()
        for j in np.flatnonzero((z > z_corr) & deep):
            what = "consistent with the primary" if cons[j] else "an eclipse"
            found.append(("flag", float(ratio[j]), f"phase-0.5 dip at alias {periods[j]:.4g} d ({W / T:g} T14), "
                                                   f"{ratio[j]:.2f} of the primary: {what}"))
    names = ", ".join(f"{p:.4g}" for p in periods[eb])
    if eb.all():
        found.append(("fail", max(eb_ratio), f"every alias EB-like: {names} d"))
    elif eb.any():
        found.append(("", max(eb_ratio), f"EB-like aliases: {names} d"))
    if n_test == 0:
        found.append(("", None, "no testable alias"))
    return found, n_test > 0


def _secondary(ctx):
    dp, sp, pnote = ctx.primary
    T = ctx.T
    widths = [m * T for m in WIDTHS_T14]
    sig = {W: ctx.sigma(W) for W in widths}
    if not (np.isfinite(sp) and np.all(np.isfinite(list(sig.values())))):
        raise _Skip("too few cadences")
    corr = 1 - T / ctx.wp  # the biweight absorbs this much of an unmasked dip
    cz, cs = THRESH["chk_sec_consistent_z"], THRESH["chk_sec_consistent_sys"]

    def consistent(d, s):
        return ((d - cz * np.hypot(np.hypot(s, sp), cs * dp) <= dp)
                & (dp <= d / corr + cz * np.hypot(np.hypot(s / corr, sp), cs * dp)))

    cmp = dp, corr, consistent
    kind = ctx.cand.kind
    if kind == "periodic":
        found, allowed = _sec_fold(ctx, widths, sig, cmp)
    else:
        found, allowed = _sec_elsewhere(ctx, widths, sig, cmp)
        if kind == "duo":
            more, testable = _sec_duo(ctx, widths, sig, cmp)
            found, allowed = found + more, allowed or testable
    if not allowed:
        raise _Skip("no allowed box")
    statuses = {f[0] for f in found}
    status = "fail" if "fail" in statuses else "flag" if "flag" in statuses else "pass"
    ratios = [f[1] for f in found if f[1] is not None]
    notes = [f[2] for f in found if f[0] == status and f[2]] + [f[2] for f in found if f[0] != status and f[2]]
    return status, (max(ratios) if ratios else None), _join(*notes, pnote)


def run_checks(star, cand, stellar, others=()):
    """The nine checks of one candidate, in NAMES order. stellar is one fetch_tic_params row (dict) or None; others are
    the star's other candidates, which only the secondary check reads. A check that raises flags with an 'error:'
    note and the rest still run (section 12)."""
    ctx = _Context(star, cand, stellar, others)
    checks = (_gap_edge, _momentum_dump, _background, _shape, _size, _density, _centroid, _odd_even, _secondary)
    out = []
    for name, check in zip(NAMES, checks):
        threshold = ""
        try:
            threshold = _THRESHOLDS[name].format(**THRESH)
            status, value, note = check(ctx)
        except _Skip as skip:
            status, value, note = "skip", None, str(skip)
        except Exception as exc:  # a broken check flags: a skip would let it pass unseen
            status, value, note = "flag", None, f"error: {type(exc).__name__}: {exc}"
        if value is not None and not np.isfinite(value):
            value, note = None, _join(note, f"value {value} not finite")
        out.append(CheckResult(name, status, None if value is None else float(value), threshold, note))
    return out


def review_inputs(star, cand):
    """What the shape check fits, for the review page: the masked re-detrend rd = (t, f, err), the D2 transit
    times, section 5's data shape = (dt, f, err) and its free transit fit."""
    ctx = _Context(star, cand, None, ())
    return dict(rd=ctx.rd, transits=ctx.transits, shape=ctx.shape_data, fit=ctx.free_fit)


def verdict(results):
    """fail if any check fails, else flag if any flags, else pass; a skip never changes it."""
    statuses = {r.status for r in results}
    return "fail" if "fail" in statuses else "flag" if "flag" in statuses else "pass"


def write_checks(run_dir, results_by_id):
    """Write run_dir/checks.jsonl, one {id, verdict, results} line per candidate in dict order, atomically."""
    out = Path(run_dir) / "checks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_text("".join(json.dumps({"id": i, "verdict": verdict(rs), "results": [asdict(r) for r in rs]},
                                       allow_nan=False) + "\n" for i, rs in results_by_id.items()))
    os.replace(part, out)
    return out


def read_checks(run_dir):
    out = {}
    for line in (Path(run_dir) / "checks.jsonl").read_text().splitlines():
        d = json.loads(line)
        out[d["id"]] = [CheckResult(**r) for r in d["results"]]
    return out
