"""Search stage: single events per detrending window, duos with their surviving period aliases, periodic
signals (linked events and BLS) and mono candidates, all measured on the prepare stage's detrended flux."""
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from pathlib import Path

import numpy as np
from transitleastsquares.grid import period_grid

from . import config, engine

# Definitional numbers; decision thresholds live in config.TH.
CADENCE_D = 2 / 1440  # TESS 2-min cadence: box coverage = n_in * CADENCE_D / D
GAP_MIN_D = 0.3  # a stretch between consecutive good cadences longer than this is a gap
LOCAL_HALF_D = 3.0  # local_sigma measures box depths within +-3 d of the event
LOCAL_MIN_DEPTHS = 10  # with fewer qualifying depths, local_sigma is NaN
NMS_MIN_D = 0.5  # a peak suppresses +-max(D, 0.5 d)
COVERAGE_MIN = 0.5  # a box measures a dip (event seed, predicted transit) when >= 50% of it is good cadences
ALIAS_MIN_DURATIONS = 2.0  # trial periods dT/n go down to 2 D
ALIAS_BLOCK = 128  # alias periods checked per block, which bounds memory
DEPTH_SIGMAS, DURATION_REL = 2.0, 0.2  # consistent events: depths within 2 sigma, durations within 20%
DEPTH_SYS = 0.15  # depth error floor as a fraction of depth: windows and transits scatter beyond formal sigma
TIMING_FRAC = 0.1  # an event t0 is good to max(T0_STEP_D, 0.1 D)
MEMBER_TOL, MEMBER_DUR_MAX = 0.5, 2.0  # a periodic member: within 0.5 D_cand + sigma_t, at most 2 D_cand long
OVERLAP = 0.5  # two boxes overlap when their mid-times are within 0.5 (D1 + D2)
LINK_TOL = 0.5  # a link needs |dT - n P| < 0.5 D
LINK_MAX_N = 50  # trial periods dT/n per event pair stop at n = 50, which bounds the linking cost
DEDUPE_PERIOD_REL, DEDUPE_EPOCH = 0.01, 0.5  # one signal: periods within 1% and epochs within 0.5 D
BLS_WINDOW = 1.0
BLS_OVERSAMPLING = 3
BLS_MIN_SPAN_D = 3.0  # shorter spans give period_grid fewer than its 100 periods (it then warns, or fails)
MAX_SIGNALS = 3
MIN_CADENCES = 10  # the engine's min_points: fewer usable cadences cannot hold one valid box


@dataclass
class Event:
    """One transit-like dip. Times and durations in days (BTJD); depth relative to the detrended flux."""
    tic: int
    t0: float
    duration: float
    depth: float
    snr_d: float
    snr_white: float
    window: float
    sector: int
    n_in: int
    dist_gap: float
    dist_dump: float


@dataclass
class Candidate:
    """kind is 'mono', 'duo' or 'periodic'; aliases are a duo's surviving dT/n, longest first, and its period is
    aliases[0]."""
    id: str
    tic: int
    kind: str
    events: list[Event]
    period: float | None
    aliases: list[float]
    t0: float
    duration: float
    depth: float
    snr: float
    sde: float | None


def _usable(star, window, idx=slice(None)):
    """Mask over the cadences idx: good, with a finite flat[window] and a finite, positive flat_err[window],
    so the engine keeps every one of them."""
    err = star.flat_err[window][idx]
    return star.good[idx] & np.isfinite(star.flat[window][idx]) & np.isfinite(err) & (err > 0)


def _inputs(star, window, idx):
    """t, r = flat[window] - 1 and ivar = flat_err[window]**-2 at the cadences idx."""
    return star.time[idx], star.flat[window][idx] - 1, star.flat_err[window][idx] ** -2


def _segments(star):
    """(first, last) good cadence time of each sector."""
    t, s = star.time[star.good], star.sector[star.good]
    return [(t[s == k][0], t[s == k][-1]) for k in np.unique(s)]


def _events(star, t0, duration, depth, snr_d, snr_white, window, n_in):
    """Events at the times t0 (other arguments broadcast), located against gaps, sector edges and
    momentum dumps; sector = that of the nearest good cadence."""
    t0 = np.asarray(t0, dtype=np.float64)
    tg, sg = star.time[star.good], star.sector[star.good]
    big = np.flatnonzero(np.diff(tg) > GAP_MIN_D)
    lo, hi = tg[big], tg[big + 1]
    inside_or_to_gap = np.maximum(np.maximum(lo - t0[:, None], t0[:, None] - hi), 0).min(axis=1, initial=np.inf)
    to_edge = np.abs(t0[:, None] - np.ravel(_segments(star))).min(axis=1)
    dumps = star.time[(star.quality & config.BIT_MOMENTUM_DUMP) != 0]
    dist_dump = np.abs(t0[:, None] - dumps).min(axis=1, initial=np.inf)
    i = np.searchsorted(tg, t0).clip(1, tg.size - 1)
    i = np.where(t0 - tg[i - 1] <= tg[i] - t0, i - 1, i)
    cols = np.broadcast_arrays(t0, duration, depth, snr_d, snr_white, window, sg[i], n_in,
                               np.minimum(inside_or_to_gap, to_edge), dist_dump)
    return [Event(int(star.tic), float(a), float(b), float(c), float(d), float(e), float(f), int(g), int(h),
                  float(k), float(m)) for a, b, c, d, e, f, g, h, k, m in zip(*cols)]


def local_sigma(star, window, t0, duration):
    """1.4826 MAD of single-duration box depths on flat[window] - 1 at grid t0 within +-3 d of t0, excluding
    |dt0| < duration; NaN when fewer than 10 depths qualify."""
    i, j = np.searchsorted(star.time, [t0 - LOCAL_HALF_D - duration, t0 + LOCAL_HALF_D + duration])
    idx = i + np.flatnonzero(_usable(star, window, slice(i, j)))
    if idx.size < MIN_CADENCES:
        return np.nan
    res = engine.single_box_search(*_inputs(star, window, idx), [duration])
    dt = np.abs(res["t0"] - t0)
    d = res["depth"][(dt <= LOCAL_HALF_D) & (dt >= duration) & np.isfinite(res["depth"])]
    if d.size < LOCAL_MIN_DEPTHS:
        return np.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def _peaks(res, floor):
    """Greedy non-maximum suppression on best-per-t0 snr_d: the highest value >= floor, then suppress
    +-max(D, NMS_MIN_D) around it, repeat. Only boxes with coverage >= COVERAGE_MIN are eligible: the
    global sigma_D understates the noise of a box that is mostly gap."""
    t0, snr, dur = res["t0"], res["snr_d"], res["duration"]
    order = np.flatnonzero((snr >= floor) & (res["n_in"] * CADENCE_D >= COVERAGE_MIN * dur))
    free = np.ones(t0.size, bool)
    peaks = []
    for k in order[np.argsort(-snr[order], kind="stable")]:
        if free[k]:
            peaks.append(k)
            r = max(dur[k], NMS_MIN_D)
            free[np.searchsorted(t0, t0[k] - r):np.searchsorted(t0, t0[k] + r, "right")] = False
    return peaks


def find_events(star):
    """Events from every detrending window, sorted by t0: peaks of raw snr_d >= the event floor, kept when
    depth / fmax(local_sigma, global sigma_D) clears it too; the stronger of overlapping events wins."""
    floor = min(config.TH["mono_trigger"], config.TH["duo_each"])
    rows = []
    for w in config.WINDOWS_D:
        keep = _usable(star, w)
        if keep.sum() < MIN_CADENCES:
            continue
        durs = config.durations(w)
        res = engine.single_box_search(*_inputs(star, w, keep), durs)
        for k in _peaks(res, floor):
            t0, d, depth = res["t0"][k], res["duration"][k], res["depth"][k]
            snr = depth / np.fmax(local_sigma(star, w, t0, d), res["sigma_d"][np.searchsorted(durs, d)])
            if snr >= floor:
                rows.append((snr, t0, d, depth, res["snr_white"][k], w, res["n_in"][k]))
    kept = []
    for row in sorted(rows, key=lambda r: -r[0]):
        if all(abs(row[1] - q[1]) >= OVERLAP * (row[2] + q[2]) for q in kept):
            kept.append(row)
    if not kept:
        return []
    snr, t0, d, depth, white, w, n_in = zip(*sorted(kept, key=lambda r: r[1]))
    return _events(star, t0, d, depth, snr, white, w, n_in)


def _box_search(star, window, duration, use=None):
    """One single-duration box search on flat[window] - 1 over the usable cadences (within `use` if given);
    None when fewer than MIN_CADENCES of them remain."""
    keep = _usable(star, window) if use is None else _usable(star, window) & use
    if keep.sum() < MIN_CADENCES:
        return None
    return engine.single_box_search(*_inputs(star, window, keep), [duration])


def _measure(boxes, duration, times):
    """A _box_search result read at the grid t0 nearest each time: dict of t0, depth, snr_d, snr_white,
    n_in and coverage arrays, NaN off the grid."""
    grid = boxes["t0"]
    k = np.rint((np.asarray(times, dtype=np.float64) - grid[0]) / config.T0_STEP_D).astype(np.int64)
    on = (k >= 0) & (k < grid.size)
    k = k.clip(0, grid.size - 1)
    out = {key: np.where(on, boxes[key][k], np.nan) for key in ("t0", "depth", "snr_d", "snr_white", "n_in")}
    out["coverage"] = out["n_in"] * CADENCE_D / duration
    return out


def _predicted(segments, t_ref, periods):
    """Every t_ref + k*P inside a segment, for each P in periods: (period index, k, time) arrays. Times in
    gaps between segments are never generated."""
    idx, ks = [], []
    for a, b in segments:
        lo = np.ceil((a - t_ref) / periods)
        n = np.maximum(np.floor((b - t_ref) / periods) - lo + 1, 0).astype(np.int64)
        i = np.repeat(np.arange(periods.size), n)
        idx.append(i)
        ks.append(lo[i] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    i, k = np.concatenate(idx), np.concatenate(ks)
    return i, k, t_ref + k * periods[i]


def _sigma_t(duration):
    """Timing error of an event t0 with this duration: max(T0_STEP_D, TIMING_FRAC * D)."""
    return max(config.T0_STEP_D, TIMING_FRAC * duration)


def _rule_out_flags(boxes, d):
    """Per grid t0: True when every box within +-D/2 has coverage >= COVERAGE_MIN and the largest box depth
    among them is below alias_drop_snr * sigma_D, so a transit predicted there is ruled out. Counted as
    a sliding sum of failing boxes, with positions past either end of the grid failing."""
    limit = config.TH["alias_drop_snr"] * boxes["sigma_d"][0]
    fail = ~((boxes["n_in"] * CADENCE_D / d >= COVERAGE_MIN) & (boxes["depth"] < limit))  # NaN depth fails
    h = int(d / 2 / config.T0_STEP_D)
    c = np.cumsum(np.concatenate([[0], np.ones(h, int), fail, np.ones(h, int)]))
    return c[2 * h + 1:] == c[:-2 * h - 1]


def _survivors(flags, t_grid, segments, t1, dt, d, n):
    """The periods dt/n that good data does not rule out, longest first. A predicted transit t1 + k P_n
    (k != 0, n: the pair itself) sits at x = k/n; it is testable when its timing error
    sigma_t * sqrt((1 - x)^2 + x^2) is at most D/2, and a testable time rules P_n out when the flag at its
    nearest grid t0 (t_grid: the first) is set. Without flags (too few usable cadences) nothing is testable."""
    if flags is None:
        return dt / n
    ruled_out = np.zeros(n.size, bool)
    # predicted times grow as n^2 (~1e8 over a multi-year span when D is short): take n in blocks
    for first in range(0, n.size, ALIAS_BLOCK):
        nb = n[first:first + ALIAS_BLOCK]
        i, k, times = _predicted(segments, t1, dt / nb)
        x = k / nb[i]
        g = np.rint((times - t_grid) / config.T0_STEP_D).astype(np.int64)
        on = (k != 0) & (k != nb[i]) & (_sigma_t(d) * np.hypot(1 - x, x) <= d / 2) & (g >= 0) & (g < flags.size)
        ruled_out[first + i[on][flags[g[on]]]] = True
    return dt / n[~ruled_out]


def _surviving(star, events, pairs, n_max):
    """{(i, j): _survivors of n = 1 .. n_max(dt, D)} for event pairs i < j, with D the pair's mean duration,
    measured on the stronger event's window. Pairs that share (window, D) share one box search."""
    segments = _segments(star)

    def key(pair):
        a, b = events[pair[0]], events[pair[1]]
        return max(a, b, key=lambda e: e.snr_d).window, (a.duration + b.duration) / 2

    out = {}
    for (w, d), group in groupby(sorted(pairs, key=key), key=key):
        boxes = _box_search(star, w, d)
        flags, t_grid = (None, None) if boxes is None else (_rule_out_flags(boxes, d), boxes["t0"][0])
        for i, j in group:
            dt = events[j].t0 - events[i].t0
            out[i, j] = _survivors(flags, t_grid, segments, events[i].t0, dt, d, np.arange(1, n_max(dt, d) + 1))
    return out


def _consistency(events):
    """Pairwise consistency matrix. Depths agree within 2 u, u_i = hypot(d_i / snr_i, DEPTH_SYS d_i).
    Durations agree within 20%, where a duration at its window's longest grid duration is only a lower
    bound: it agrees with any duration at least as long."""
    d = np.array([e.depth for e in events])
    u = np.hypot(d / np.array([e.snr_d for e in events]), DEPTH_SYS * d)
    dur = np.array([e.duration for e in events])
    capped = np.array([e.duration == config.durations(e.window)[-1] for e in events], dtype=bool)
    longer = dur >= dur[:, None]  # [i, j]: D_j >= D_i
    return ((np.abs(d[:, None] - d) <= DEPTH_SIGMAS * np.hypot(u[:, None], u))
            & ((np.abs(dur[:, None] - dur) <= DURATION_REL * np.maximum(dur[:, None], dur))
               | (capped[:, None] & longer) | (capped & longer.T)))


def _link(events, pool, ok, trials):
    """(member indices, P, t0) for the surviving trial period whose members of the pool mask span the most
    distinct epochs (>= min_transits; ties to the largest P), with P and t0 refined by least squares on
    (epoch, t0); None if no period links enough. trials holds each consistent pair's surviving dT/n; an event
    links to the pair's first event i when it is consistent with it and |dT - n P| < LINK_TOL * mean(D_i, D)."""
    t = np.array([e.t0 for e in events])
    dur = np.array([e.duration for e in events])
    best_n, best_p, best_m = config.TH["min_transits"] - 1, np.inf, None
    for i, j in sorted(trials):
        p = trials[i, j]
        if not (pool[i] and pool[j]) or p.size == 0:
            continue
        sep = t - t[i]
        epoch = np.round(sep / p[:, None])
        member = pool & ok[i] & (np.abs(sep - epoch * p[:, None]) < LINK_TOL * (dur[i] + dur) / 2)
        # events are sorted by t0, so epochs rise along a row: count the members whose epoch is new
        seen = np.maximum.accumulate(np.where(member, epoch, -np.inf), axis=1)
        count = (member[:, 1:] & (epoch[:, 1:] > seen[:, :-1])).sum(axis=1) + member[:, 0]
        b = int(np.argmax(count))  # first maximum: the largest P of this pair
        if (count[b], p[b]) > (best_n, best_p):
            best_n, best_p, best_m = count[b], p[b], member[b]
    if best_m is None:
        return None
    idx = np.flatnonzero(best_m)
    period, t0 = np.polyfit(np.round((t[idx] - t[idx[0]]) / best_p), t[idx], 1)
    return idx, float(period), float(t0)


def _joint(tic, kind, events, period, aliases, t0):
    """Candidate from events: mean duration, inverse-variance mean depth (s = depth / snr_d) and
    snr = sqrt(sum snr_d^2)."""
    snr = np.array([e.snr_d for e in events])
    d = np.array([e.depth for e in events])
    w = (snr / d) ** 2
    return Candidate(id="", tic=int(tic), kind=kind, events=list(events), period=period, aliases=aliases,
                     t0=float(t0), duration=float(np.mean([e.duration for e in events])),
                     depth=float(np.sum(w * d) / np.sum(w)), snr=float(np.sqrt(np.sum(snr**2))), sde=None)


def _part_of(e, c):
    """True when the event is one of a periodic candidate's events, or lies within
    MEMBER_TOL * D_cand + sigma_t of one of its predicted mid-times and lasts at most MEMBER_DUR_MAX * D_cand.
    An event whose box reaches a gap or sector edge (dist_gap < D_event) needs only to overlap a predicted
    transit, at any duration."""
    phase = abs((e.t0 - c.t0 + c.period / 2) % c.period - c.period / 2)
    if e.dist_gap < e.duration:  # a partly covered box wins the duration choice: sigma_D assumes full coverage
        return e in c.events or phase < OVERLAP * (e.duration + c.duration)
    return e in c.events or (phase < MEMBER_TOL * c.duration + _sigma_t(c.duration)
                             and e.duration <= MEMBER_DUR_MAX * c.duration)


def _assign_ids(cands):
    """ids f"{tic}-{kind}-{t0:.3f}", made unique by appending -2, -3, ... in candidate order."""
    seen = Counter()
    for c in cands:
        base = f"{c.tic}-{c.kind}-{c.t0:.3f}"
        seen[base] += 1
        c.id = base if seen[base] == 1 else f"{base}-{seen[base]}"
    return cands


def link_events(star, events):
    """Periodic candidates from links over >= min_transits distinct epochs, repeated on the events left over
    (an accepted link takes its members and every other event that belongs to it), then a duo for every pair
    of events in different sectors that passes duo_each, duo_combined and the consistency test, has an event
    that belongs to no periodic candidate and keeps at least one alias. Trial periods of links and duo aliases
    pass the same data check; a duo's period is its longest surviving alias."""
    th = config.TH
    events = sorted(events, key=lambda e: e.t0)
    ok = _consistency(events)
    pairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(ok, 1)))]
    trials = _surviving(star, events, pairs, lambda dt, d: min(LINK_MAX_N, int(dt / (ALIAS_MIN_DURATIONS * d))))
    periodic, pool = [], np.ones(len(events), bool)
    while (found := _link(events, pool, ok, trials)) is not None:
        idx, period, t0 = found
        periodic.append(_joint(star.tic, "periodic", [events[k] for k in idx], period, [], t0))
        pool &= ~np.array([_part_of(e, periodic[-1]) for e in events])  # its members and its other transits
    duo_pairs = []
    for i, j in pairs:
        a, b = events[i], events[j]
        if (a.sector != b.sector and min(a.snr_d, b.snr_d) >= th["duo_each"]
                and np.hypot(a.snr_d, b.snr_d) >= th["duo_combined"]
                and not all(any(_part_of(e, p) for p in periodic) for e in (a, b))):
            duo_pairs.append((i, j))
    aliases = _surviving(star, events, duo_pairs, lambda dt, d: int(dt / (ALIAS_MIN_DURATIONS * d)))
    duos = [_joint(star.tic, "duo", [events[i], events[j]], float(aliases[i, j][0]), aliases[i, j].tolist(),
                   events[i].t0) for i, j in duo_pairs if aliases[i, j].size]
    return _assign_ids(periodic + duos)


def find_periodic(star):
    """BLS on flat[1.0] over the Ofir grid up to min(span/2, P_MAX_D). A peak is accepted on SDE, the
    combined SNR and >= min_transits transits with SNR >= per_transit_snr (each transit measured by a
    single-duration box at D_bls), then every predicted transit is masked and BLS runs again: at most
    MAX_SIGNALS signals, stopping at the first rejected peak or when fewer than MIN_CADENCES usable cadences
    remain. No search when the usable cadences span less than BLS_MIN_SPAN_D. A candidate's t0 is its first
    covered predicted transit, and its events sit at the predicted mid-times."""
    th = config.TH
    use = _usable(star, BLS_WINDOW)
    t = star.time[use]
    if t.size < MIN_CADENCES or t[-1] - t[0] < BLS_MIN_SPAN_D:
        return []
    span = t[-1] - t[0]
    periods = period_grid(R_star=1, M_star=1, time_span=span, period_min=config.P_MIN_D,
                          period_max=min(span / 2, config.P_MAX_D), oversampling_factor=BLS_OVERSAMPLING)
    durs = config.durations(BLS_WINDOW)
    cands = []
    for _ in range(MAX_SIGNALS):
        if use.sum() < MIN_CADENCES:
            break
        pg = engine.bls(*_inputs(star, BLS_WINDOW, use), periods, durs)
        finite = np.flatnonzero(np.isfinite(pg["power"]))
        if finite.size == 0:
            break
        power = pg["power"][finite]
        sde = (power.max() - power.mean()) / power.std()
        k = finite[np.argmax(power)]
        period, t0, dur = periods[k], pg["transit_time"][k], pg["duration"][k]
        _, _, times = _predicted(_segments(star), t0, np.array([period]))
        m = _measure(_box_search(star, BLS_WINDOW, dur, use), dur, times)
        on = m["coverage"] >= COVERAGE_MIN
        snr_i = m["snr_d"][on]
        snr = snr_i.sum() / np.sqrt(snr_i.size) if snr_i.size else 0.0
        if not (sde >= th["sde"] and snr >= th["periodic_snr"]
                and np.sum(snr_i >= th["per_transit_snr"]) >= th["min_transits"]):
            break
        events = _events(star, times[on], dur, m["depth"][on], snr_i, m["snr_white"][on], BLS_WINDOW,
                         m["n_in"][on])
        # t0 is the first covered predicted mid-time: transit_time can lie in a gap
        cands.append(Candidate(id="", tic=int(star.tic), kind="periodic", events=events, period=float(period),
                               aliases=[], t0=events[0].t0, duration=float(dur), depth=float(pg["depth"][k]),
                               snr=float(snr), sde=float(sde)))
        phase = (star.time - t0) % period
        use &= np.minimum(phase, period - phase) >= dur  # masks |t - t_mid| < D_bls at every predicted transit
    return _assign_ids(cands)


def _merge(bls, linked):
    """A BLS and a linked candidate with periods within 1% and epochs within 0.5 D (modulo the period) are
    one signal: keep the higher snr and add the other's events that overlap none of its own. The BLS SDE is kept."""
    linked, out = list(linked), []
    for b in bls:
        same = next((c for c in linked if abs(c.period / b.period - 1) < DEDUPE_PERIOD_REL
                     and abs((c.t0 - b.t0 + b.period / 2) % b.period - b.period / 2)
                     < DEDUPE_EPOCH * max(b.duration, c.duration)), None)
        if same is None:
            out.append(b)
            continue
        linked.remove(same)
        keep, other = (b, same) if b.snr >= same.snr else (same, b)
        extra = [e for e in other.events
                 if all(abs(e.t0 - k.t0) >= OVERLAP * (e.duration + k.duration) for k in keep.events)]
        out.append(replace(keep, events=sorted(keep.events + extra, key=lambda e: e.t0), sde=b.sde))
    return out + linked


def search_star(star):
    """Candidates of one star in the order periodic, duo, mono. A duo whose events each belong to a periodic
    candidate, the same one or two different ones, is dropped; events with snr_d >= mono_candidate outside every
    duo and periodic candidate become monos."""
    events = find_events(star)
    linked = link_events(star, events)
    periodic = _merge(find_periodic(star), [c for c in linked if c.kind == "periodic"])
    duos = [c for c in linked
            if c.kind == "duo" and not all(any(_part_of(e, p) for p in periodic) for e in c.events)]
    in_duo = [e for c in duos for e in c.events]
    monos = [_joint(star.tic, "mono", [e], None, [], e.t0) for e in events
             if e.snr_d >= config.TH["mono_candidate"] and e not in in_duo
             and not any(_part_of(e, p) for p in periodic)]
    return _assign_ids(periodic + duos + monos)


def write_candidates(run_dir, cands):
    """Write run_dir/candidates.jsonl, one candidate per line with its events, atomically; returns run_dir."""
    out = Path(run_dir) / "candidates.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_text("".join(json.dumps(asdict(c)) + "\n" for c in cands))
    os.replace(part, out)
    return Path(run_dir)


def read_candidates(run_dir):
    cands = []
    for line in (Path(run_dir) / "candidates.jsonl").read_text().splitlines():
        d = json.loads(line)
        cands.append(Candidate(**{**d, "events": [Event(**e) for e in d["events"]]}))
    return cands
