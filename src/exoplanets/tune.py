"""Task 13 threshold tuning (rulings R48), offline on a loose-cut calibration run and its injection run: candidate cuts
filter the stored candidates (a dropped duo releases its events as monos by search_star's mono rule), the checks re-run
under trial thresholds on the stars rebuilt from the raw light curves, and the counts use blindtest's matching. Writes
DATA_DIR/tuning/{UTC stamp}/grid.csv and chosen.json.

usage: uv run python -m exoplanets.tune CALIB_RUN INJECT_RUN
"""
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import blindtest, checks, config, fetch, fit, prepare, search
from .timeconv import bjd_to_btjd, btjd_to_bjd, has_period

MONO = tuple(np.round(np.arange(10.0, 30.01, 0.5), 1).tolist())  # mono_candidate, never below the loose run's 10.0
DUO = (9.8,) + tuple(np.round(np.arange(10.0, 30.01, 0.5), 1).tolist())  # duo_combined, never below its 9.8
# vetting variants: TH overrides tried on every cut, a key left out keeping the runs' value; one is the runs' own
VET = tuple(dict(chk_edge_fail_t14=f, chk_sec_consistent_z=z, chk_density_max_duty=m)
            for f in (0.0, 0.05, 0.25, 2.0) for z in (3.0, 1.0, 0.0) for m in (np.inf, 1 / 3))
NEUTRAL = dict(chk_edge_fail_t14=0.0, chk_density_max_duty=np.inf)  # keys added after the runs, at today's behaviour
PLANET_RP_MAX = 22.0  # R_earth: an injection that needs a larger planet is not a planet (R48 section 3)
OBJECTIVE = ["inj_ps_rec15", "inj_ps_rec", "recovery_all"]  # maximised in this order
EPS = 1e-9  # rates are compared to the limits with this tolerance
SHOW = ["rules", "fa_null", "fa_null_rate", "fa_inv", "fa_inv_rate", "recovery_snr15", "fp_rejection", "fa_rejection",
        "inj_ps_rec15", "inj_ps_rec", "recovery_all"]


def _run(run_id, set_name):
    """The run's directory, refused unless its run.json names set_name; a run with star errors is refused too."""
    d = config.DATA_DIR / "runs" / run_id
    got = json.loads((d / "run.json").read_text()).get("set_name")
    if got != set_name:
        raise ValueError(f"run {run_id} is a run of set {got!r}, not {set_name!r}")
    if (d / "errors.jsonl").exists():
        raise ValueError(f"run {run_id} has star errors; tuning counts every star")
    return d


def cut(cands, mono_candidate, duo_combined):
    """One star's stored candidates under trial cuts, in search_star's order. A duo below duo_combined drops and each of
    its events becomes a mono when it clears mono_candidate and belongs to no surviving duo and no periodic candidate
    (search_star's mono rule); a mono below mono_candidate drops; periodic candidates never change."""
    periodic = [c for c in cands if c.kind == "periodic"]
    duos = [c for c in cands if c.kind == "duo" and np.hypot(*(e.snr_d for e in c.events)) >= duo_combined]
    in_duo = [e for c in duos for e in c.events]
    freed = []
    for c in cands:
        if c.kind == "duo" and not any(c is d for d in duos):
            freed += [e for e in c.events if e.snr_d >= mono_candidate and e not in in_duo and e not in freed
                      and not any(search._part_of(e, p) for p in periodic)]
    monos = [c for c in cands if c.kind == "mono" and c.events[0].snr_d >= mono_candidate]
    monos += search._assign_ids([search._joint(e.tic, "mono", [e], None, [], e.t0) for e in freed])
    return periodic + duos + sorted(monos, key=lambda c: c.t0)


def _star(tic, urls, params=None):
    """The star as the runs built it: raw sectors, with the injection multiplied in when given, through build_star."""
    raw = [prepare.read_sector(fetch.local_path(u)) for u in urls]
    return prepare.build_star(tic, raw if params is None else blindtest.inject(raw, params))


def _verdicts(star, cands, stellar, axes):
    """{(cut index, variant index): [(candidate, verdict)]} over the grid axes (mono, duo, vetting variants), the
    others being the cut's other survivors. checks read others only in the secondary check, where a mono or duo sees
    only the periodic others (which no cut drops), so one run of the checks serves every cut whose relevant others are
    the same."""
    mono, duo, vet = axes
    cuts = [cut(cands, m, d) for m, d in itertools.product(mono, duo)]
    out, done = {}, {}
    for v, over in enumerate(vet):
        config.TH.update(over)
        for i, kept in enumerate(cuts):
            out[i, v] = []
            for c in kept:
                others = [o for o in kept if o is not c]
                key = (c.id, v, frozenset(o.id for o in others if "periodic" in (c.kind, o.kind)))
                if key not in done:
                    done[key] = checks.verdict(checks.run_checks(star, c, stellar, others=others))
                out[i, v].append((c, done[key]))
    return out


def _table(ver, value):
    """value(pairs) for every grid set, as a (cuts, variants) array."""
    n_cuts, n_variants = (max(k) + 1 for k in zip(*ver))
    return np.array([[value(ver[i, v]) for v in range(n_variants)] for i in range(n_cuts)])


def _seen(ver):
    """Every candidate that survives some cut."""
    return list({c.id: c for pairs in ver.values() for c, _ in pairs}.values())


def _by_tic(run_dir):
    out = {}
    for c in search.read_candidates(run_dir):
        out.setdefault(c.tic, []).append(c)
    return out


def _planet_snr(star, row):
    """score's expected SNR of a labelled planet."""
    if not math.isfinite(row["epoch_bjd"]):
        return math.nan
    T14 = row["duration_h"] / 24
    times = blindtest.true_times(star, bjd_to_btjd(row["epoch_bjd"]),
                                 row["period_d"] if has_period(row["period_d"]) else None, T14)
    return blindtest.expected_snr(star, row["depth_ppm"] * 1e-6, T14, times)


def _job(job):
    """One calibration star (with its inverted copy) or one injection, over the whole grid."""
    kind, base, data_dir, (i0, v0), axes = job[:5]
    config.DATA_DIR = data_dir  # a spawned worker starts from the defaults
    config.TH.update(base)
    if kind == "inj":
        inj_id, tic, urls, params, cands, stellar = job[5:]
        star = _star(tic, urls, params)
        ver = _verdicts(star, cands, stellar, axes)
        truth = dict(duration_h=params["T14"] * 24, period_d=params["period"], epoch_bjd=btjd_to_bjd(params["t0"]))
        hit = {c.id: blindtest._hits(c, truth, star) for c in _seen(ver)}
        return dict(found=_table(ver, lambda p: any(hit[c.id] for c, _ in p)),
                    recovered=_table(ver, lambda p: any(hit[c.id] and v != "fail" for c, v in p)),
                    loose={f"inj/{inj_id}": {c.id: v for c, v in ver[i0, v0]}})
    tic, urls, cands, icands, stellar, rows = job[5:]
    star = _star(tic, urls)
    ver, iver = _verdicts(star, cands, stellar, axes), _verdicts(blindtest.invert(star), icands, stellar, axes)
    bad = lambda pairs: sum(v != "fail" for _, v in pairs)
    loose = {"": {c.id: v for c, v in ver[i0, v0]}, "inverted": {c.id: v for c, v in iver[i0, v0]}}
    out = dict(category=rows[0]["category"], fa=_table(ver, bad), fa_inv=_table(iver, bad), planets=[], fp=[],
               fa_rows=[], loose=loose)
    for row in rows:
        hit = {c.id: blindtest._hits(c, row, star) for c in _seen(ver)}
        hits = lambda pairs: [v for c, v in pairs if hit[c.id]]
        if row["category"] == "host" and row["disposition"] in ("CP", "KP"):
            out["planets"].append((_planet_snr(star, row), _table(ver, lambda p: any(v != "fail" for v in hits(p)))))
        elif row["category"] in ("fp", "fa"):
            out["fp" if row["category"] == "fp" else "fa_rows"].append(
                (_table(ver, lambda p: bool(hits(p))),
                 _table(ver, lambda p: bool(hits(p)) and all(v in ("fail", "flag") for v in hits(p)))))
    return out


def _ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.asarray(den) > 0)


def evaluate(calib_id, inject_id, workers=None):
    """Every grid set on the two runs: (grid DataFrame, mismatches of the re-run at the loose thresholds against the
    stored verdicts and injection outcomes, as (where, what, stored, re-run) tuples)."""
    calib, inject = _run(calib_id, "calib"), _run(inject_id, "calib-injections")
    base = json.loads((calib / "th.json").read_text())["TH"]
    if json.loads((inject / "th.json").read_text())["TH"] != base:
        raise ValueError(f"runs {calib_id} and {inject_id} used different thresholds")
    ref = {**NEUTRAL, **base}  # the runs' own values
    keys = list(dict.fromkeys(k for over in VET for k in over))
    vet = tuple({k: over.get(k, ref[k]) for k in keys} for over in VET)  # every variant sets every key it varies
    loose = (MONO.index(base["mono_candidate"]) * len(DUO) + DUO.index(base["duo_combined"]),
             vet.index({k: ref[k] for k in keys}))
    root = config.DATA_DIR / "blindtest"
    labels = pd.read_csv(root / "labels" / "calib.csv", keep_default_na=False, na_values=[""])
    labels["disposition"] = labels.disposition.fillna("").astype(str).str.strip().str.upper()
    targets = pd.read_csv(root / "calib" / "targets.csv", dtype={"sectors": str})
    targets["sectors"] = targets.sectors.map(lambda s: [int(x) for x in s.split()])
    urls = blindtest.star_urls(targets)
    stellar = {int(r["tic"]): r for r in blindtest._lines(calib / "stellar.jsonl")}
    cands, icands = _by_tic(calib), _by_tic(calib / "inverted")
    inj = pd.read_csv(inject / "injections.csv", keep_default_na=False, float_precision="round_trip")
    head = (base, config.DATA_DIR, loose, (MONO, DUO, vet))
    jobs = [("calib", *head, t, urls[t], cands.get(t, []), icands.get(t, []), stellar.get(t),
             labels[labels.tic == t].to_dict("records")) for t in urls]
    jobs += [("inj", *head, r.inj_id, r.tic, urls[r.tic],
              dict(t0=r.t0_btjd, period=r.period_d, k=r.k, b=r.b, T14=r.T14_d),
              search.read_candidates(inject / "inj" / r.inj_id), stellar.get(r.tic)) for r in inj.itertuples()]
    saved = dict(config.TH)
    try:
        if workers == 1:
            res = [_job(j) for j in jobs]
        else:
            with ProcessPoolExecutor(workers) as pool:
                res = list(pool.map(_job, jobs))
    finally:
        config.TH.clear()
        config.TH.update(saved)
    cal, ires = res[:len(urls)], res[len(urls):]

    got = {}  # run-relative directory -> {candidate id: verdict} at the loose thresholds
    for run_id, r in [(calib_id, r) for r in cal] + [(inject_id, r) for r in ires]:
        for sub, verdicts in r["loose"].items():
            got.setdefault(f"{run_id}/{sub}".rstrip("/"), {}).update(verdicts)
    mismatches = []
    for where, have in got.items():
        stored = {i: checks.verdict(rs) for i, rs in checks.read_checks(config.DATA_DIR / "runs" / where).items()}
        mismatches += [(where, i, stored.get(i), have.get(i)) for i in sorted(stored.keys() | have.keys())
                       if stored.get(i) != have.get(i)]
    for row, r in zip(inj.itertuples(), ires):
        for what in ("found", "recovered"):
            if bool(getattr(row, what)) != bool(r[what][loose]):
                mismatches.append((f"{inject_id}/inj/{row.inj_id}", what, bool(getattr(row, what)),
                                   bool(r[what][loose])))

    planets = [p for r in cal for p in r["planets"]]
    snr = np.array([s for s, _ in planets])
    rec = np.array([t for _, t in planets])
    fp, fa = ([x for r in cal for x in r[k]] for k in ("fp", "fa_rows"))  # (detected, rejected) tables
    detected = lambda rows: sum(d for d, _ in rows)
    rejection = lambda rows: _ratio(sum(j for _, j in rows), detected(rows)) if rows else np.nan
    n_null = sum(r["category"] == "null" for r in cal)
    fa_null = sum(r["fa"] for r in cal if r["category"] == "null")
    fa_inv = sum(r["fa_inv"] for r in cal)
    rad = np.array([stellar.get(t, {}).get("rad") or np.nan for t in inj.tic], dtype=float)
    ps = ~(inj.k.values * rad * fit.R_EARTH_PER_R_SUN > PLANET_RP_MAX)  # no radius: counted
    isnr = inj.expected_snr.values
    found, irec = np.array([r["found"] for r in ires]), np.array([r["recovered"] for r in ires])
    frac = lambda mask, x: x[mask].mean(axis=0) if mask.any() else np.full(x.shape[1:], np.nan)
    cols = dict(fa_null=fa_null, fa_null_rate=fa_null / n_null, fa_inv=fa_inv, fa_inv_rate=fa_inv / len(cal),
                recovery_all=frac(np.ones(len(rec), bool), rec), recovery_snr15=frac(snr >= 15, rec),
                fp_rejection=rejection(fp), fp_detected=detected(fp), fa_rejection=rejection(fa),
                fa_detected=detected(fa),
                inj_ps_rec15=frac(ps & (isnr >= 15), irec), inj_ps_rec=frac(ps, irec),
                inj_ps_found15=frac(ps & (isnr >= 15), found), inj_rec15=frac(isnr >= 15, irec),
                inj_rec=frac(np.ones(len(inj), bool), irec))
    for lo, hi in blindtest.SNR_BINS:
        inb = (isnr >= lo) & (isnr < hi)
        cols[f"inj_ps_rec_{lo}-{hi}"], cols[f"inj_rec_{lo}-{hi}"] = frac(ps & inb, irec), frac(inb, irec)
    sets = [dict(mono_candidate=m, duo_combined=d, **over)
            for (m, d), over in itertools.product(itertools.product(MONO, DUO), vet)]
    grid = pd.DataFrame(sets).assign(rules=[sum(s[k] != ref[k] for k in keys) for s in sets])  # vetting changes
    grid = grid.assign(**{k: np.broadcast_to(v, (len(MONO) * len(DUO), len(vet))).ravel() for k, v in cols.items()})
    return grid, mismatches


def _meets(grid):
    """Constraint 2 of the objective. A rejection with no labelled row detected lets none through, so it meets it."""
    return ((grid.recovery_snr15 >= 0.90) & (grid.fp_rejection.fillna(1.0) >= 0.80)
            & (grid.fa_rejection.fillna(1.0) >= 0.80))


def _order(rows, first=()):
    """rows best first: by `first` ascending, then the objective, then fewer false alarms, then grid order."""
    rows = rows.assign(fa=rows.fa_null + rows.fa_inv)
    asc = [True] * len(first) + [False] * len(OBJECTIVE) + [True]
    return rows.sort_values([*first, *OBJECTIVE, "fa"], ascending=asc).drop(columns="fa")


def choose(grid):
    """The objective's set (R48 section 4) as (grid row, FA limit), or (None, None) when no set meets the constraints.
    The 0.04 margin holds unless it costs more than 5 points of planet-sized recovery at SNR >= 15; within 2 points of
    the best of that, the simpler rule set wins."""
    ok = grid[_meets(grid)]
    pools = {lim: ok[(ok.fa_null_rate <= lim + EPS) & (ok.fa_inv_rate <= lim + EPS)] for lim in (0.04, 0.05)}
    if pools[0.05].empty:
        return None, None
    margin = pools[0.04]
    lim = 0.04 if len(margin) and pools[0.05].inj_ps_rec15.max() - margin.inj_ps_rec15.max() <= 0.05 + EPS else 0.05
    pool = pools[lim]
    near = pool[pool.inj_ps_rec15 >= pool.inj_ps_rec15.max() - 0.02 - EPS]
    return _order(near, ["rules"]).iloc[0], lim


def frontier(grid):
    """The trade-off when the inverted-copy limit cannot be met: among the sets meeting every other constraint, for
    each rule count the objective's best set at each count of inverted-copy false alarms, keeping only the counts that
    buy more planet-sized recovery at SNR >= 15."""
    out = []
    for _, rows in grid[_meets(grid) & (grid.fa_null_rate <= 0.05 + EPS)].groupby("rules"):
        top = -np.inf
        for _, same in rows.groupby("fa_inv"):
            best = _order(same).iloc[0]
            if best.inj_ps_rec15 > top + EPS:
                out.append(best)
                top = best.inj_ps_rec15
    return pd.DataFrame(out, columns=grid.columns)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: uv run python -m exoplanets.tune CALIB_RUN INJECT_RUN", file=sys.stderr)
        return 2
    grid, mismatches = evaluate(*args)
    if mismatches:
        print(f"reproduction check FAILED, not tuning: {len(mismatches)} stored verdicts or outcomes differ "
              "(where, what, stored, re-run):")
        for m in mismatches:
            print("  ", *m)
        return 1
    print("reproduction check: every stored verdict and injection outcome reproduced at the loose thresholds")
    out = config.DATA_DIR / "tuning" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    grid.to_csv(out / "grid.csv", index=False)
    row, lim = choose(grid)
    front = frontier(grid)
    keys = ["mono_candidate", "duo_combined", *(c for c in grid.columns if c.startswith("chk_"))]
    chosen = dict(calib_run=args[0], inject_run=args[1], feasible=row is not None, fa_limit=lim,
                  TH=None if row is None else {k: float(row[k]) for k in keys},
                  metrics=None if row is None else row.to_dict(), frontier=front.to_dict("records"))
    (out / "chosen.json").write_text(json.dumps(chosen, indent=2, default=lambda x: x.item()) + "\n")
    table = {"loose run": grid.iloc[0]}
    table.update({"config.TH": r for _, r in grid[np.logical_and.reduce([grid[k] == config.TH[k] for k in keys])]
                  .iterrows()})
    if row is not None:
        table[f"chosen (FA <= {lim})"] = row
    else:
        table.update({f"frontier {i}": r for i, (_, r) in enumerate(front.iterrows())})
        print("no set meets every constraint: the frontier below trades inverted-copy false alarms for recovery")
    print(f"{len(grid)} sets; wrote {out}")
    table = pd.DataFrame(list(table.values()), index=list(table))
    print(table[keys + SHOW].to_string(float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
