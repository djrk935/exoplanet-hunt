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


def _match(row, times, d_cand, fallback_d, period=None):
    """(m, indices of times matched) for one catalog row, or None. m is None for a period-less row."""
    p, e = row.get("period_d"), row.get("epoch_bjd")
    if not _finite(e):
        return None
    e = bjd_to_btjd(e)
    dh = row.get("duration_h")
    d_row = dh / 24 if _finite(dh) and dh > 0 else None
    if d_row is not None and not 0.5 <= d_cand / d_row <= 2:
        return None
    tol = max(0.5 * (d_row or fallback_d), ONE_HOUR)
    if not has_period(p):
        hit = [i for i, t in enumerate(times) if abs(t - e) < tol]
        return (None, hit) if hit else None
    for m in MULTIPLIERS:
        if period is not None and not abs(period - m * p) < 0.01 * m * p:
            continue
        hit = [i for i, t in enumerate(times) if _epoch_ok(t, e, m * p, tol)]
        # a periodic candidate needs every event on the grid; a mono or duo event only needs its own
        if hit and (period is None or len(hit) == len(times)):
            return m, hit
    return None


def label(cand, known, tces):
    """(label, matches) for one candidate. Rows are matched on the same TIC only."""
    periodic = cand.kind == "periodic"
    times = [e.t0 for e in cand.events] or [cand.t0]
    found = []  # (kind, row, m, event indices)
    for kind, table in (("known", known), ("tce", tces)):
        for row in table[table["tic"] == cand.tic].to_dict("records"):
            if periodic:
                hit = _match(row, times, cand.duration, cand.duration, cand.period)
                if hit is None and not has_period(row.get("period_d")):
                    hit = _match(row, times, cand.duration, cand.duration)
                if hit:
                    found.append((kind, row, hit[0], list(range(len(cand.events)))))
                continue
            m, idx = None, []
            for i, ev in enumerate(cand.events):
                hit = _match(row, [ev.t0], ev.duration, ev.duration)
                if hit:
                    m = hit[0] if not idx else m
                    idx.append(i)
            if idx:
                found.append((kind, row, m, idx))
    matches = []
    for kind, row, m, idx in found:
        lab = _row_label(row) if kind == "known" else "TCE"
        matches.append({**row, "kind": kind, "label": lab, "m": m, "events": idx})
    kn = [d for d in matches if d["kind"] == "known"]
    if periodic:
        covered_known, covered_all = bool(kn), bool(matches)
    else:
        n = len(cand.events)
        covered_known = len({i for d in kn for i in d["events"]}) == n
        covered_all = len({i for d in matches for i in d["events"]}) == n
    if covered_known and kn:
        return max((d["label"] for d in kn), key=RANK.get), matches
    return ("NEW-BUT-TCE-EXISTS" if covered_all and matches else "NEW"), matches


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
    """Write run_dir/novelty.jsonl, one {id, label, matches} line per id, atomically."""
    out = Path(run_dir) / "novelty.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_text("".join(
        json.dumps(_clean({"id": i, "label": lab, "matches": m}), allow_nan=False) + "\n"
        for i, (lab, m) in labels.items()))
    os.replace(part, out)
    return out


def read_labels(run_dir):
    lines = (Path(run_dir) / "novelty.jsonl").read_text().splitlines()
    return {d["id"]: (d["label"], d["matches"]) for d in map(json.loads, lines)}
