"""The six figures of a candidate, drawn with matplotlib.figure.Figure only (no pyplot state)."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .. import config, fit

EVENT_PANELS_MAX = 12
ZOOM_HALF_T14 = 5.0
NAMES = ("lc", "events", "fold", "sap", "centroid", "secondary")
GRAY, BLACK, RED = "0.65", "black", "tab:red"


def _axes(rows, height=2.2, title=None):
    fig = Figure(figsize=(9, height * rows + 0.8), layout="constrained")
    if title:
        fig.suptitle(title, fontsize=9, wrap=True)
    return fig, fig.subplots(rows, 1, squeeze=False)[:, 0]


def _none(ax):
    ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")


def _bin(x, y, width):
    """Bin means (mean x, mean y) of the points in bins of `width`; empty input gives empty output."""
    if x.size == 0:
        return x, y
    _, inv = np.unique(np.floor(x / width).astype(np.int64), return_inverse=True)
    n = np.bincount(inv)
    return np.bincount(inv, x) / n, np.bincount(inv, y) / n


def _mad_sigma(x):
    return float(fit.MAD_SIGMA * np.median(np.abs(x - np.median(x)))) if x.size else 0.0


def _save(fig, path):
    fig.savefig(path, dpi=100)


def lc(star, cand, a, path):
    secs = np.unique(star.sector[star.good])
    fig, axes = _axes(max(secs.size, 1), 1.8, f"{cand.id}: PDCSAP flux by sector")
    for ax, s in zip(axes, secs):
        m = star.good & (star.sector == s)
        ax.plot(star.time[m], star.flux[m], ".", ms=1.5, color=BLACK)
        lo, hi = star.time[m].min(), star.time[m].max()
        for e in cand.events:
            if lo <= e.t0 <= hi:
                ax.axvline(e.t0, color=RED, lw=1, alpha=0.7)
        ax.set_ylabel(f"S{s} flux")
    if secs.size == 0:
        _none(axes[0])
    axes[-1].set_xlabel("BTJD (d)")
    _save(fig, path)


def events(star, cand, a, path):
    order = sorted(range(len(cand.events)), key=lambda i: cand.events[i].t0)
    shown = order[:EVENT_PANELS_MAX]
    extra = f" (first {EVENT_PANELS_MAX} of {len(order)} events)" if len(order) > EVENT_PANELS_MAX else ""
    fig, axes = _axes(max(len(shown), 1), 2.2, f"{cand.id}: events, re-detrended flux and model{extra}")
    t, f, _ = a["inp"]["rd"]
    T, depth, f_fit = a["T"], a["depth"], a["fit"]
    tg, fg = star.time[star.good], star.flux[star.good]
    for ax, i in zip(axes, shown):
        tc = a["timings"][i]["tc"]
        m, mg = np.abs(t - tc) <= ZOOM_HALF_T14 * T, np.abs(tg - tc) <= ZOOM_HALF_T14 * T
        if not m.any():
            _none(ax)
            continue
        shift = max(3 * depth, 5 * _mad_sigma(f[m]))
        ax.plot((tg[mg] - tc) * 24, fg[mg] + shift, ".", ms=2, color=GRAY)
        ax.plot((t[m] - tc) * 24, f[m], ".", ms=2, color=BLACK)
        if a["fit_ok"]:
            grid = tc + np.linspace(-ZOOM_HALF_T14, ZOOM_HALF_T14, 400) * T
            ax.plot((grid - tc) * 24, fit.transit_model(grid, f_fit["k"], f_fit["b"], tc, T, a["period_fit"]),
                    color=RED, lw=1.2)
        ax.set_ylabel(f"BTJD {tc:.3f}", fontsize=8)
    axes[-1].set_xlabel("hours from the mid-time")
    _save(fig, path)


def fold(star, cand, a, path):
    T, f_fit = a["T"], a["fit"]
    title = (f"depth {a['depth'] * 1e6:.0f} ppm, T14 {T * 24:.2f} h, b {f_fit['b']:.2f}" if a["fit_ok"]
             else f"transit fit failed: {f_fit['note']}")
    fig, (ax,) = _axes(1, 3.5, f"{cand.id}: {title}")
    dt, f, _ = a["inp"]["shape"]
    m = np.abs(dt) <= 3 * T
    if not m.any():
        _none(ax)
    else:
        ax.plot(dt[m] * 24, f[m], ".", ms=2, color=GRAY)
        bx, by = _bin(dt[m], f[m], fit.bin_width(T))
        ax.plot(bx * 24, by, "o", ms=4, color=BLACK)
        if a["fit_ok"]:
            grid = np.linspace(-3 * T, 3 * T, 500)
            ax.plot(grid * 24, fit.transit_model(grid, f_fit["k"], f_fit["b"], f_fit["t0"], T, a["period_fit"]),
                    color=RED, lw=1.5)
    ax.set_xlabel("hours from the transit")
    _save(fig, path)


def _stack(star, cand, a, path, bits, rows, title):
    """Stack each row's series about the nearest event. A row is (label, series, scale, offset): the deviation of the
    series from its per-sector median, divided by the per-sector median of scale (1 when None), plus offset."""
    T = a["T"]
    times = np.array([e.t0 for e in cand.events] or [cand.t0])
    fig, axes = _axes(len(rows), 2.6, f"{cand.id}: {title}")
    base = np.isfinite(star.time) & ((star.quality & bits) == 0)
    for ax, (label, series, scale, offset) in zip(axes, rows):
        ok = base & np.isfinite(series) & (np.ones(series.size, bool) if scale is None else np.isfinite(scale))
        y = np.full(star.time.size, np.nan)
        dt = np.full(star.time.size, np.nan)
        dt[ok] = star.time[ok] - times[np.argmin(np.abs(star.time[ok, None] - times[None, :]), axis=1)]
        for s in np.unique(star.sector[ok]):
            m = ok & (star.sector == s)
            y[m] = (series[m] - np.median(series[m])) / (1.0 if scale is None else np.median(scale[m])) + offset
        m = ok & np.isfinite(y) & (np.abs(dt) <= 5 * T)
        if not m.any():
            _none(ax)
        else:
            ax.plot(dt[m] * 24, y[m], ".", ms=2, color=GRAY)
            bx, by = _bin(dt[m], y[m], fit.bin_width(T))
            ax.plot(bx * 24, by, "o-", ms=4, lw=1, color=BLACK)
            ax.axvspan(-T / 2 * 24, T / 2 * 24, color="tab:blue", alpha=0.15)
        ax.set_ylabel(label, fontsize=8)
    axes[-1].set_xlabel("hours from the nearest event")
    _save(fig, path)


def sap(star, cand, a, path):
    _stack(star, cand, a, path, config.VETTING_MASK | 2048,
           [("SAP / sector median", star.sap, star.sap, 1.0),
            ("(SAP_BKG - median) / median SAP", star.sap_bkg, star.sap, 0.0)], "SAP flux and background")


def centroid(star, cand, a, path):
    _stack(star, cand, a, path, config.VETTING_MASK,
           [("MOM_CENTR1 - median (px)", star.mom_centr1, None, 0.0),
            ("MOM_CENTR2 - median (px)", star.mom_centr2, None, 0.0)], "centroid motion")


def secondary(star, cand, a, results, path):
    r = next((x for x in results if x.name == "secondary"), None)
    title = "secondary: n/a" if r is None else (
        f"secondary: {r.status}, value {'n/a' if r.value is None else f'{r.value:.3g}'}, threshold: {r.threshold}")
    t, f, _ = a["inp"]["rd"]
    T, depth = a["T"], a["depth"]
    if cand.kind == "periodic":
        P = cand.period
        fig, (ax,) = _axes(1, 3.5, f"{cand.id}: {title}")
        if t.size == 0:
            _none(ax)
        else:
            ph = ((t - a["epoch"]) / P + 0.25) % 1 - 0.25
            ax.plot(ph, f, ".", ms=1.5, color=GRAY)
            bx, by = _bin(ph, f, T / (3 * P))
            ax.plot(bx, by, "o", ms=3, color=BLACK)
            ax.axvspan(0.5 - T / (2 * P), 0.5 + T / (2 * P), color="tab:blue", alpha=0.15)
            ax.axhline(1 - depth, color=RED, ls="--", lw=1)
        ax.set_xlabel("phase")
    else:
        secs = star.sector[np.searchsorted(star.time, t)]
        us = np.unique(secs)
        fig, axes = _axes(max(us.size, 1), 1.8, f"{cand.id}: {title}")
        for ax, s in zip(axes, us):
            m = secs == s
            bx, by = _bin(t[m], f[m], T / 2)
            ax.plot(bx, by, "o-", ms=2, lw=0.8, color=BLACK)
            ax.axhline(1 - depth, color=RED, ls="--", lw=1)
            for e in cand.events:
                if t[m].min() <= e.t0 <= t[m].max():
                    ax.axvline(e.t0, color="tab:blue", lw=1, alpha=0.6)
            ax.set_ylabel(f"S{s}")
        if us.size == 0:
            _none(axes[0])
        axes[-1].set_xlabel("BTJD (d)")
    _save(fig, path)


def draw_all(star, cand, a, results, outdir):
    """Write the six PNGs of one candidate into outdir."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in zip(NAMES, (lc, events, fold, sap, centroid)):
        fn(star, cand, a, out / f"{name}.png")
    secondary(star, cand, a, results, out / "secondary.png")
