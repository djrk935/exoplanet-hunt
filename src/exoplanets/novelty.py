"""Novelty labels: match each candidate against the TOI, CTOI and confirmed-planet catalogs and SPOC TCEs."""
import json
import math
import os
from pathlib import Path

import numpy as np

from .timeconv import bjd_to_btjd, has_period

MULTIPLIERS = (1, 1 / 2, 1 / 3, 2, 3)
RANK = {"KNOWN-PLANET": 3, "KNOWN-EB/FP": 2, "KNOWN-CANDIDATE": 1}
ONE_HOUR = 1 / 24
# tol widens by 3 sigma_t(n) of the catalog ephemeris, at most 0.1 of the grid step (R62a). A mono or duo event that
# needs a widening above 0.02 P to match is unresolved: shown, never counted as known, since a window that wide
# catches a random event often (23% for a loose 10-d TOI at the 0.1 P cap, against 5% unwidened). A periodic
# candidate whose period already matches the row's within 1% counts widened fits up to the cap.
TIMING_SIGMAS, TIMING_CAP, TIMING_RESOLVED = 3.0, 0.1, 0.02


def _finite(x):
    return x is not None and math.isfinite(x)


def _row_label(row):
    if row["source"] == "archive":
        return "KNOWN-PLANET"
    disp = str(row.get("disposition") or "").strip().upper()
    if row["source"] == "toi" and disp in ("CP", "KP"):
        return "KNOWN-PLANET"
    return "KNOWN-EB/FP" if disp in ("FP", "FA") else "KNOWN-CANDIDATE"


def _epoch_ok(t, epoch, step, tol):
    return abs((t - epoch + step / 2) % step - step / 2) < tol


def _row_duration(row):
    dh = row.get("duration_h")
    return dh / 24 if _finite(dh) and dh > 0 else None


def _timing(row, t, e, p):
    """(offset of t from the row's nearest predicted transit, the row's 1-sigma timing error there) in days, with e the
    epoch in BTJD; a missing catalog error counts as 0. A period-less row predicts one transit, at e."""
    se, sp = (row.get(k) if _finite(row.get(k)) else 0.0 for k in ("epoch_err_d", "period_err_d"))
    n = round((t - e) / p) if has_period(p) else 0
    return t - e - n * (p if has_period(p) else 0.0), math.hypot(se, n * sp)


def _widening(row, t, e, p, step):
    """(how far tol widens at time t on a grid of the given step: 3 sigma_t, capped at 0.1 step; whether that 3 sigma_t
    is small enough, at most 0.02 P, for a match to count)."""
    w = TIMING_SIGMAS * _timing(row, t, e, p)[1]
    return min(w, TIMING_CAP * step), w <= TIMING_RESOLVED * p


def _match(row, times, d_cand, fallback_d, period=None, multipliers=MULTIPLIERS):
    """(m, indices of times matched, indices of times unresolved) for one catalog row, or None. m is None for a
    period-less row. A candidate at m >= 1 times the row's period has a subset of its transits, so it is tested on
    the step-P grid (C1), at m < 1 on the step-mP grid; either way tol widens by the row's timing error (R62a). With
    no period given (a mono or duo event), an event inside the widened tol whose 3 sigma_t passes 0.02 P is not
    matched, and on the step-P grid it is unresolved. The duration gate holds except at m = 1 for a periodic
    candidate whose every event matches (R62b)."""
    p, e = row.get("period_d"), row.get("epoch_bjd")
    if not _finite(e):
        return None
    e = bjd_to_btjd(e)
    d_row = _row_duration(row)
    gate = d_row is None or 0.5 <= d_cand / d_row <= 2
    tol = max(0.5 * (d_row or fallback_d), ONE_HOUR)
    if not has_period(p):
        hit = [i for i, t in enumerate(times) if gate and abs(t - e) < tol]
        return (None, hit, []) if hit else None
    pending = None  # a mono or duo event's first unresolved fit, kept until no multiplier matches it outright
    for m in multipliers:
        if period is not None and not abs(period - m * p) < 0.01 * m * p:
            continue
        step = p if m >= 1 else m * p
        on, unsure = [], []
        for i, t in enumerate(times):
            w, resolved = _widening(row, t, e, p, step)
            if _epoch_ok(t, e, step, tol):
                on.append(i)
            elif _epoch_ok(t, e, step, tol + w):
                if resolved or period is not None:
                    on.append(i)
                elif m >= 1:  # off its own grid, a fit this loose is no evidence at all
                    unsure.append(i)
        full = len(on) == len(times)
        if not (gate or (m == 1 and period is not None and full)):
            continue
        # a periodic candidate needs every event on the grid; a mono or duo event only needs its own
        if on and (period is None or full):
            return m, on, unsure
        if unsure and period is None and pending is None:
            pending = m, [], unsure
    return pending


def _evidence(row, times, durs, matched, overlap):
    """What the review shows of one row against the candidate's events (durs: the durations they were matched with):
    offset_h, the signed offset from the row's nearest predicted transit with the largest size over the events
    (hours), and offset_sigma, the largest in units of the row's timing error there (None without one);
    too_uncertain, True when an event the row does not match lies inside tol + 3 sigma_t but outside the tol the cap
    allows (R62a: ephemeris too uncertain); overlaps, the unmatched events whose box overlaps the row's predicted
    transit (only when overlap is set: known rows against a mono or duo, R62c)."""
    out = dict(offset_h=None, offset_sigma=None, too_uncertain=False, overlaps=[])
    p, e = row.get("period_d"), row.get("epoch_bjd")
    if not _finite(e):
        return out
    e = bjd_to_btjd(e)
    tm = [_timing(row, t, e, p) for t in times]
    z = [off / sig for off, sig in tm if sig > 0]
    matched = set(matched)
    free = [i for i in range(len(times)) if i not in matched]
    d_row = _row_duration(row)

    def capped(i):
        w = TIMING_SIGMAS * tm[i][1]
        return w > TIMING_CAP * p and abs(tm[i][0]) < max(0.5 * (d_row or durs[i]), ONE_HOUR) + w

    out.update(offset_h=max((off for off, _ in tm), key=abs) * 24, offset_sigma=max(z, key=abs) if z else None,
               too_uncertain=has_period(p) and any(capped(i) for i in free))
    if overlap:
        out["overlaps"] = [i for i in free if abs(tm[i][0]) < (durs[i] + (d_row or durs[i])) / 2]
    return out


def label(cand, known, tces):
    """(label, rows) for one candidate. rows holds every catalog row of the candidate's TIC, known rows first, then
    TCEs, each with kind, its row label, the events it matched (indices, empty when none) with the multiplier m of
    each, and _evidence's fields. A mono or duo event matches a row on its own (R38a). A periodic candidate matches a
    row with every event at one m, else event by event at m = 1 (R62). The candidate is known when known rows cover
    every event, labelled by R13's precedence over them (an unresolved event, R62a, is not covered); NEW-BUT-TCE-EXISTS when known rows and TCEs together cover
    every event; else NEW. A box that only overlaps a predicted transit never makes a candidate known (R62c)."""
    periodic = cand.kind == "periodic"
    times = [e.t0 for e in cand.events] or [cand.t0]
    durs = [cand.duration] * len(times) if periodic else [e.duration for e in cand.events] or [cand.duration]
    rows = []
    for kind, table in (("known", known), ("tce", tces)):
        for row in table[table["tic"] == cand.tic].to_dict("records"):
            full = _match(row, times, cand.duration, cand.duration, cand.period) if periodic else None
            if full:
                idx, ms, unsure = list(range(len(times))), [full[0]] * len(times), []
            else:
                idx, ms, unsure = [], [], []
                for i, (t, d) in enumerate(zip(times, durs)):
                    hit = _match(row, [t], d, d, multipliers=(1,) if periodic else MULTIPLIERS)
                    if hit and hit[1]:
                        idx.append(i)
                        ms.append(hit[0])
                    elif hit:
                        unsure.append(i)
            ev = _evidence(row, times, durs, idx, kind == "known" and not periodic)
            ev["too_uncertain"] = ev["too_uncertain"] or bool(unsure)
            rows.append({**row, "kind": kind, "label": _row_label(row) if kind == "known" else "TCE", "m": ms,
                         "events": idx, "unresolved": unsure, **ev})
    kn = [r for r in rows if r["kind"] == "known" and r["events"]]
    if len({i for r in kn for i in r["events"]}) == len(times):
        return max((r["label"] for r in kn), key=RANK.get), rows
    covered = len({i for r in rows for i in r["events"]}) == len(times)
    return ("NEW-BUT-TCE-EXISTS" if covered else "NEW"), rows


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_labels(run_dir, labels):
    """Write run_dir/novelty.jsonl, one {id, label, matches} line per id (matches: label's rows), atomically: the text
    is built before the .part file opens, and synced before the rename."""
    out = Path(run_dir) / "novelty.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    text = "".join(json.dumps(_clean({"id": i, "label": lab, "matches": m}), allow_nan=False) + "\n"
                   for i, (lab, m) in labels.items())
    with open(part, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, out)
    return out


def read_labels(run_dir):
    lines = (Path(run_dir) / "novelty.jsonl").read_text().splitlines()
    return {d["id"]: (d["label"], d["matches"]) for d in map(json.loads, lines)}
