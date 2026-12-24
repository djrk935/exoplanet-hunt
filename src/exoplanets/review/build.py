"""Review stage: read a run directory, analyse each candidate once, and write the review pages and their plots."""
import html
import json
import math
import string
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import checks, fit, prepare
from ..novelty import read_labels
from ..search import read_candidates
from . import plots

VERDICT_RANK = dict(zip(("pass", "flag", "fail"), range(3)))
GROUP_TOL = 0.5  # two events are one when their mid-times differ by less than 0.5 of the longer duration
FIGURES = (
    ("lc", "PDCSAP flux by sector with the events marked"),
    ("events", "Zoom on each event: re-detrended flux, the transit model, and the raw flux shifted up"),
    ("fold", "Re-detrended flux folded on the transits, with bin means and the transit fit"),
    ("sap", "SAP flux and SAP_BKG around the events, with bin means"),
    ("centroid", "MOM_CENTR1 and MOM_CENTR2 around the events, with bin means"),
    ("secondary", "Secondary search: re-detrended flux folded (periodic) or binned by sector"),
)


def num(x, fmt=".3f"):
    """Format a number: None and NaN print n/a, infinities inf / -inf."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return format(x, fmt)


def ephemeris(times, errs, period):
    """(epoch, epoch_err, period, period_err) of a weighted linear fit to mid-times: the epoch is the fitted mid-time
    at the transit number nearest the weighted mean number, which decorrelates it from the period. None with fewer
    than 2 finite times or one transit number."""
    times, errs = np.asarray(times, dtype=np.float64), np.asarray(errs, dtype=np.float64)
    ok = np.isfinite(times) & np.isfinite(errs) & (errs > 0)
    times, errs = times[ok], errs[ok]
    if times.size < 2:
        return None
    n = np.rint((times - times[0]) / period)
    if np.unique(n).size < 2:
        return None
    x = times - times[0]
    (slope, icpt), cov = np.polyfit(n, x, 1, w=1 / errs, cov="unscaled")
    chi2 = float(np.sum(((x - (slope * n + icpt)) / errs) ** 2))
    if times.size >= 3 and chi2 / (times.size - 2) > 1:
        cov = cov * chi2 / (times.size - 2)
    ref = float(np.rint(np.sum(n / errs ** 2) / np.sum(errs ** -2.0)))
    var = cov[0, 0] * ref ** 2 + 2 * cov[0, 1] * ref + cov[1, 1]
    out = (float(times[0] + slope * ref + icpt), float(np.sqrt(var)), float(slope), float(np.sqrt(cov[0, 0])))
    return out if all(map(math.isfinite, out)) else None


def groups(cands):
    """Groups of candidates that share an event, each a list of ids, in the order of `cands` (groups by their first
    member): the connected components of the relation within 0.5 of the longer duration, per TIC."""
    spans = [[(e.t0, e.duration) for e in c.events] or [(c.t0, c.duration)] for c in cands]
    parent = list(range(len(cands)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(cands):
        for j in range(i):
            if cands[j].tic == a.tic and any(abs(t1 - t2) < GROUP_TOL * max(d1, d2)
                                              for t1, d1 in spans[i] for t2, d2 in spans[j]):
                parent[find(i)] = find(j)
    out = {}
    for i, c in enumerate(cands):
        out.setdefault(find(i), []).append(c.id)
    return list(out.values())


def analyse(star, cand):
    """Everything the page, the plots and the dossier need from one candidate and its star, computed once."""
    inp = checks.review_inputs(star, cand)
    f = inp["fit"]
    fit_ok = bool(f["ok"])
    T = f["duration"] if fit_ok else cand.duration
    depth = f["depth"] if fit_ok else cand.depth
    period_fit = cand.period if cand.kind == "periodic" else None
    timings = []
    for e in cand.events:
        if fit_ok:
            m = fit.fit_mid_time(*inp["rd"], e.t0, f["k"], f["b"], T, period_fit)
            timings.append({**m, "tc": m["tc"] if m["ok"] else e.t0})
        else:
            timings.append(dict(tc=e.t0, tc_err=np.nan, at_bound=False, ok=False, note="no transit fit"))
    good = [m for m in timings if m["ok"] and not m["at_bound"] and m["tc_err"] > 0]
    epoch_err = period_err = None
    period = cand.period if cand.kind == "periodic" else None
    eph = ephemeris([m["tc"] for m in good], [m["tc_err"] for m in good], period) if period else None
    if eph:
        epoch, epoch_err, period, period_err = eph
    elif period:
        epoch = cand.t0 + f["t0"] if fit_ok else cand.t0
    elif timings:
        epoch = timings[0]["tc"]
        epoch_err = timings[0]["tc_err"] if timings[0]["ok"] else None
    else:
        epoch = cand.t0
    return dict(inp=inp, fit=f, fit_ok=fit_ok, T=float(T), depth=float(depth), period_fit=period_fit,
                timings=timings, epoch=float(epoch), epoch_err=epoch_err, period=period, period_err=period_err,
                no_ephemeris=bool(period and not eph))


@dataclass
class Item:
    """One candidate with everything the page and the report show."""
    cand: object
    star: object
    a: dict
    results: list
    verdict: str
    label: str
    matches: list
    stellar: dict | None
    catalog_day: str
    peers: list
    error: str | None = None  # why the page could not be built (m1); a, and star, are None when analysis failed


HUNT_LABELS = ("NEW", "NEW-BUT-TCE-EXISTS")


def load_run(run_dir, only=None, hunt=False):
    """The candidates of a run directory as Items, in candidates.jsonl order, or just the one with id `only` (analysed
    alone; ValueError when it is unknown), or with hunt=True only those labelled NEW or NEW-BUT-TCE-EXISTS whose
    verdict is not fail; ValueError when run.json or a check or novelty line is missing. Each star is loaded once; a
    candidate whose star or analysis raises gets the error in Item.error and the others still load."""
    run_dir = Path(run_dir)
    try:
        day = json.loads((run_dir / "run.json").read_text())["catalog_day"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("run.json with catalog_day is required") from None
    cands = read_candidates(run_dir)
    res, labs = checks.read_checks(run_dir), read_labels(run_dir)
    for what, table in (("checks.jsonl", res), ("novelty.jsonl", labs)):
        missing = [c.id for c in cands if c.id not in table]
        if missing:
            raise ValueError(f"missing from {what}: {', '.join(missing)}")
    if only is not None:
        if only not in {c.id for c in cands}:
            raise ValueError(f"unknown candidate id: {only}")
        cands = [c for c in cands if c.id == only]
    if hunt:
        cands = [c for c in cands if labs[c.id][0] in HUNT_LABELS and checks.verdict(res[c.id]) != "fail"]
    path = run_dir / "stellar.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    stellar = {int(r["tic"]): r for r in rows}
    stars, items = {}, []
    for c in cands:
        label, matches = labs[c.id]
        try:
            if c.tic not in stars:
                stars[c.tic] = prepare.load_star(c.tic)
            a, error = analyse(stars[c.tic], c), None
        except Exception as e:  # one candidate's failure must not stop the whole review (m1)
            a, error = None, f"{type(e).__name__}: {e}"
        items.append(Item(c, stars.get(c.tic), a, res[c.id], checks.verdict(res[c.id]), label, matches,
                          stellar.get(c.tic), day, [], error))
    return items


def order(items, others=()):
    """Index order as (group label, Item): groups by their best member, members by (verdict rank, -snr). The label is
    G1, G2, ... for groups of 2 or more, else empty; each Item gets its peers. others are the run's candidates that
    are not reviewed (a hunt's filtered ones): they still join groups and show as peers."""
    items = sorted(items, key=lambda i: (VERDICT_RANK[i.verdict], -i.cand.snr))
    by_id = {i.cand.id: i for i in items}
    out, n = [], 0
    for g in groups([i.cand for i in items] + list(others)):
        if g[0] not in by_id:  # reviewed candidates come first, so this group has none
            continue
        n += len(g) > 1
        for cid in (x for x in g if x in by_id):
            by_id[cid].peers = [p for p in g if p != cid]
            out.append((f"G{n}" if len(g) > 1 else "", by_id[cid]))
    return out


def verdict_text(item):
    n = sum(r.status == "skip" for r in item.results)
    return f"{item.verdict}, {n} skipped" if n else item.verdict


def novelty_text(item):
    """The index's novelty cell: the label, and the known rows whose predicted transit an event overlaps (R62c)."""
    names = [m.get("name") or "" for m in item.matches if m.get("overlaps")]
    return item.label + ("; overlaps the predicted transit of " + ", ".join(names) if names else "")


def identity(item):
    """(name, value) pairs of the star's identity."""
    s, m = item.stellar or {}, item.star.meta
    crowd = ", ".join(f"S{k}: {num(v, '.3f')}" for k, v in sorted(m.get("crowdsap", {}).items()))
    why = m.get("skip_reasons", {})
    skipped = ", ".join(f"{k} ({why[k]})" if k in why else str(k) for k in m["skipped_sectors"])
    return [("Sectors", ", ".join(map(str, m["sectors"])) or "none"), ("Skipped sectors", skipped or "none"),
            ("CROWDSAP by sector", crowd or "n/a"), ("Tmag", num(s.get("tmag"), ".2f")),
            ("Teff (K)", num(s.get("teff"), ".0f")), ("R* (R_sun)", num(s.get("rad"), ".3f")),
            ("M* (M_sun)", num(s.get("mass"), ".3f")), ("rho* (solar)", num(s.get("rho"), ".3f"))]


def period_text(item):
    c, a = item.cand, item.a
    if c.kind == "periodic":
        err = "" if a["period_err"] is None else f" ± {a['period_err']:.6f}"
        return f"{a['period']:.6f}{err} d"
    if c.kind == "duo":
        return "dT/n: " + ", ".join(f"{p:.4f}" for p in c.aliases) + " d"
    return "unknown (single transit)"


def epoch_text(item):
    a = item.a
    err = "" if a["epoch_err"] is None else f" ± {a['epoch_err']:.6f}"
    return f"{a['epoch'] + 2457000.0:.6f}{err}"


def event_rows(item):
    """One row per event: number, mid-time BJD_TDB, error (min), depth (ppm), duration (h), SNR, sector, note."""
    rows = []
    for i, (e, m) in enumerate(zip(item.cand.events, item.a["timings"]), 1):
        err = m["tc_err"] * 1440 if m["ok"] else None
        rows.append([i, f"{m['tc'] + 2457000.0:.6f}", num(err, ".2f"), f"{e.depth * 1e6:.0f}",
                     f"{e.duration * 24:.2f}", f"{e.snr_d:.1f}", e.sector, "at bound" if m["at_bound"] else m["note"]])
    return rows


EVENT_HEAD = ["#", "Mid-time (BJD_TDB)", "Error (min)", "Depth (ppm)", "Duration (h)", "SNR", "Sector", "Note"]


def warnings(item):
    a, w = item.a, []
    if not a["fit_ok"]:
        w.append(f"The transit fit failed: {a['fit']['note']}")
    bad = sum(1 for m in a["timings"] if not m["ok"]) if a["fit_ok"] else 0
    if bad:
        w.append(f"{bad} of {len(a['timings'])} per-event timing fits failed")
    if a["no_ephemeris"]:
        w.append("No ephemeris could be fitted; the epoch is the search value and has no uncertainty")
    s = item.stellar or {}
    gone = [k for k in ("rad", "mass", "rho", "teff", "tmag") if s.get(k) is None]
    if gone:
        w.append("Missing stellar values: " + ", ".join(gone))
    w += [f"Check {r.name}: {r.note}" for r in item.results if r.note.startswith("error:")]
    for m in item.matches:
        if m.get("unresolved"):
            ev = m["unresolved"]
            w.append(f"May be {m.get('name') or m.get('source_file') or 'a catalog row'} ({m.get('label')}): its "
                     f"ephemeris is too uncertain to tell, event{'s' if len(ev) > 1 else ''} "
                     + ", ".join(str(i + 1) for i in ev))
        if m.get("overlaps"):
            ev = m["overlaps"]
            w.append(f"Overlaps the predicted transit of {m.get('name')} ({m.get('label')}), "
                     f"event{'s' if len(ev) > 1 else ''} " + ", ".join(str(i + 1) for i in ev))
    return w


# ---- HTML -------------------------------------------------------------------------------------------------

class Raw(str):
    """Markup that is already escaped."""


def esc(x):
    return x if isinstance(x, Raw) else html.escape(str(x), quote=True)


def table(head, rows, caption=None, row_head=False):
    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    th = "".join(f'<th scope="col">{esc(h)}</th>' for h in head)
    body = ""
    for r in rows:
        cells = [f'<th scope="row">{esc(c)}</th>' if row_head and k == 0 else f"<td>{esc(c)}</td>"
                 for k, c in enumerate(r)]
        body += "<tr>" + "".join(cells) + "</tr>\n"
    return f"<table>{cap}<thead><tr>{th}</tr></thead><tbody>\n{body}</tbody></table>\n"


def check_rows(results):
    return [[r.name, r.status, num(r.value, ".4g"), r.threshold, r.note] for r in results]


CHECK_HEAD = ["Check", "Status", "Value", "Threshold", "Note"]


def _harmonics(m):
    ms = m if isinstance(m, list) else [m]  # rows written before the per-event multipliers hold one m
    return ", ".join(dict.fromkeys(num(x, "g") for x in ms)) or "-"


def _row_note(m):
    notes = ["ephemeris too uncertain"] if m.get("too_uncertain") else []
    if m.get("unresolved"):
        notes.append("unresolved at event " + ", ".join(str(i + 1) for i in m["unresolved"]))
    if m.get("overlaps"):
        notes.append("overlaps its predicted transit at event " + ", ".join(str(i + 1) for i in m["overlaps"]))
    return "; ".join(notes)


def novelty_rows(matches):
    """One row per catalog row of the star: the events it matches with their multipliers m, and the offset from its
    nearest predicted transit, the largest over the events, in hours and in its timing sigma."""
    return [[m.get("kind"), m.get("name") or m.get("source_file") or "", m.get("label"), m.get("disposition") or "",
             num(m.get("period_d"), ".5f"), num(m.get("epoch_bjd"), ".4f"), num(m.get("duration_h"), ".2f"),
             num(m.get("depth_ppm"), ".0f"), _harmonics(m.get("m")),
             ", ".join(str(i + 1) for i in m.get("events", [])) or "-", num(m.get("offset_h"), "+.2f"),
             num(m.get("offset_sigma"), "+.1f"), _row_note(m)]
            for m in matches]


NOVELTY_HEAD = ["Kind", "Name", "Label", "Disposition", "Period (d)", "Epoch (BJD)", "Duration (h)", "Depth (ppm)",
                "Harmonic m", "Events", "Offset (h)", "Offset (\u03c3)", "Note"]


def link(cid, text=None):
    return Raw(f'<a href="{esc(urllib.parse.quote(cid))}.html">{esc(text or cid)}</a>')


def index_period(c):
    if c.kind == "periodic":
        return f"{c.period:.5f}"
    if c.kind == "duo":
        return "dT/n: " + ", ".join(f"{p:.3f}" for p in c.aliases[:3]) + (", ..." if len(c.aliases) > 3 else "")
    return "-"


def decision_form(cid):
    return (f'<form id="decision" data-cand-id="{esc(cid)}"><h2>Decision</h2>\n'
            '<p><button type="button" data-verdict="keep">Keep</button>'
            '<button type="button" data-verdict="reject">Reject</button>'
            '<button type="button" data-verdict="unsure">Unsure</button></p>\n'
            '<p><label for="note">Note</label><br><textarea id="note" maxlength="2000"></textarea></p>\n'
            '<p id="status" role="status" aria-live="polite"></p></form>\n')


def error_page(item):
    return (f'<p><a href="index.html">Back to the index</a></p><h1>{esc(item.cand.id)}</h1>\n'
            + decision_form(item.cand.id) + f"<h2>Page error</h2><p>This page could not be built: {esc(item.error)}</p>\n"
            + "<h2>Checks</h2>" + table(CHECK_HEAD, check_rows(item.results), row_head=True))


def candidate_page(item, shown=None):
    """The page of one candidate; a peer not in `shown` (when given) is not reviewed and gets no link."""
    c, a = item.cand, item.a
    peers = Raw(", ".join(link(p) if shown is None or p in shown else esc(f"{p} (not reviewed)")
                          for p in item.peers) or "none")
    summary = [
        ("Kind", c.kind), ("TIC", c.tic), ("Period" if c.kind == "periodic" else "Period options", period_text(item)),
        ("Epoch (BJD_TDB)", epoch_text(item)),
        ("Depth, fit (ppm)", num(a["depth"] * 1e6 if a["fit_ok"] else None, ".0f")),
        ("Depth, search (ppm)", f"{c.depth * 1e6:.0f}"),
        ("Duration, fit (h)", num(a["T"] * 24 if a["fit_ok"] else None, ".2f")),
        ("Duration, search (h)", f"{c.duration * 24:.2f}"), ("SNR", f"{c.snr:.1f}"), ("SDE", num(c.sde, ".1f")),
        ("Checks verdict", verdict_text(item)), ("Novelty label", item.label), ("Shares an event with", peers)]
    figs = "".join(
        f'<figure><img src="{esc(urllib.parse.quote(c.id))}/{n}.png" alt="{esc(c.id + ": " + cap)}">'
        f"<figcaption>{esc(cap)}</figcaption></figure>\n" for n, cap in FIGURES)
    nov = f"Catalog snapshot {item.catalog_day}" if item.matches else "No matching catalog rows"
    warn = warnings(item)
    wh = "<h2>Warnings</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in warn) + "</ul>" if warn else ""
    body = (f'<p><a href="index.html">Back to the index</a></p><h1>{esc(c.id)}</h1>\n' + decision_form(c.id)
            + "<h2>Summary</h2>" + table(["Field", "Value"], summary, row_head=True)
            + "<h2>Identity</h2>" + table(["Field", "Value"], identity(item), row_head=True)
            + "<h2>Plots</h2>" + figs
            + "<h2>Checks</h2>" + table(CHECK_HEAD, check_rows(item.results), row_head=True)
            + "<h2>Novelty</h2>" + (table(NOVELTY_HEAD, novelty_rows(item.matches), nov) if item.matches
                                    else f"<p>{esc(nov)}.</p>")
            + "<h2>Transit events</h2>" + table(EVENT_HEAD, event_rows(item)) + wh)
    return body


def build_review(run_dir):
    """Write run_dir/review/index.html, one page per candidate and its PNGs; returns the index path. A hunt run
    (set_name "hunt" in run.json) reviews only its NEW candidates that do not fail. A candidate whose page cannot be
    built gets an error page, a mark in the index and a line on stderr; the others are still built."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    items = load_run(run_dir, hunt=meta.get("set_name") == "hunt")
    shown = {it.cand.id for it in items}
    ordered = order(items, [c for c in read_candidates(run_dir) if c.id not in shown])
    out = run_dir / "review"
    out.mkdir(exist_ok=True)
    template = string.Template(Path(__file__).with_name("page.html").read_text(encoding="utf-8"))
    day = items[0].catalog_day if items else ""
    for _, it in ordered:
        if it.error is None:
            try:
                plots.draw_all(it.star, it.cand, it.a, it.results, out / it.cand.id)
                body = candidate_page(it, shown)
            except Exception as e:  # one candidate's failure must not stop the whole review (m1)
                it.error = f"{type(e).__name__}: {e}"
        if it.error is not None:
            print(f"{it.cand.id}: page not built, {it.error}", file=sys.stderr)
            body = error_page(it)
        (out / f"{it.cand.id}.html").write_text(template.substitute(title=esc(it.cand.id), body=body),
                                                encoding="utf-8")
    rows = [[gid, Raw(link(it.cand.id) + (" (page error)" if it.error else "")), it.cand.tic, it.cand.kind,
             index_period(it.cand), f"{it.cand.depth * 1e6:.0f}", f"{it.cand.duration * 24:.2f}",
             f"{it.cand.snr:.1f}", verdict_text(it), novelty_text(it),
             Raw(f'<span data-decision-for="{esc(it.cand.id)}">n/a</span>')] for gid, it in ordered]
    head = ["Group", "Candidate", "TIC", "Kind", "Period (d)", "Depth (ppm)", "Duration (h)", "SNR", "Checks",
            "Novelty", "Decision"]
    body = (f"<h1>Review: {esc(run_dir.name)}</h1>\n<p>Catalog snapshot {esc(day)}. "
            f"{len(items)} candidates.</p>\n" + table(head, rows))
    path = out / "index.html"
    path.write_text(template.substitute(title=esc(f"Review: {run_dir.name}"), body=body), encoding="utf-8")
    return path
