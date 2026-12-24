"""Blind test: a seeded sample of labelled stars, a run that sees only TIC IDs and sectors, and a score that joins
the labels afterwards."""
import json
import math
import os
import time
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import _core, catalogs, checks, config, fetch, fit, novelty, prepare, search
from .manifest import star_table
from .timeconv import bjd_to_btjd, btjd_to_bjd, has_period

POOL_FACTOR = 40  # null candidates drawn per wanted null star, before Tmag matching
EXCLUDED = frozenset({150428135})  # TOI-700 is kept out of both sets
LABEL_COLS = ["tic", "category", "name", "period_d", "epoch_bjd", "duration_h", "depth_ppm", "disposition"]
TIMING_COLS = ["tic", "prepare_s", "search_s", "checks_s", "novelty_s", "invert_s", "total_s"]
SNR_BINS = [(0, 7), (7, 10), (10, 15), (15, 30), (30, math.inf)]
STAGES = ("prepare", "search", "checks", "novelty", "invert")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    os.replace(part, path)


def pick_sectors(sectors, max_sectors) -> list[int]:
    """All sectors, or max_sectors of them spread evenly over the sorted list."""
    s = sorted(int(x) for x in sectors)
    if len(s) <= max_sectors:
        return s
    return [s[i] for i in np.round(np.linspace(0, len(s) - 1, max_sectors)).astype(int)]


# ---------------------------------------------------------------- sample

def _split(rng, eligible, n, category):
    perm = rng.permutation(np.array(sorted(eligible), dtype=np.int64))
    if len(perm) < 2 * n:
        warnings.warn(f"only {len(perm)} eligible {category} stars for 2 x {n}: calib gets half, test the rest")
        k = math.ceil(len(perm) / 2)
        return list(perm[:k]), list(perm[k:])
    return list(perm[:n]), list(perm[n:2 * n])


def _pick_nulls(pool, tmag, host_tmag, n):
    """n pool members whose Tmag distribution follows the host deciles (pool order within a bin; a short bin
    borrows from the nearest bins). pool: TICs in draw order, all with a finite tmag."""
    host_tmag = host_tmag[np.isfinite(host_tmag)]
    inner = np.quantile(host_tmag, np.arange(1, 10) / 10) if host_tmag.size else np.array([])
    nbins = inner.size + 1
    quota = [n // nbins + (b < n % nbins) for b in range(nbins)]
    bin_of = {t: int(np.searchsorted(inner, tmag[t], side="right")) for t in pool}
    picked, short = [], []
    for b in range(nbins):
        own = [t for t in pool if bin_of[t] == b][:quota[b]]
        picked += own
        short.append(quota[b] - len(own))
    for b in range(nbins):
        left = sorted((t for t in pool if t not in picked), key=lambda t: (abs(bin_of[t] - b), bin_of[t]))
        picked += left[:short[b]]
    if len(picked) < n:
        warnings.warn(f"only {len(picked)} null stars found for {n} wanted")
    return picked


def build_sample(day, seed=20261222, n_hosts=50, n_null=50, n_fp=50, n_fa=50, max_sectors=6) -> None:
    """Write the calib and test target lists, their labels and sample.json under DATA_DIR/blindtest."""
    path = config.DATA_DIR / "manifest" / "files.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: build the manifest first")
    stars = star_table(pd.read_parquet(path))
    sectors = dict(zip(stars.tic.astype(int), stars.sectors))
    known = catalogs.load_known(day)
    disp = known.disposition.fillna("").astype(str).str.strip().str.upper()
    toi = known.source == "toi"
    host_tics = set(known.tic[toi & disp.isin(["CP", "KP"])])
    only = lambda d: set(known.tic[toi & (disp == d)]) - set(known.tic[~(toi & (disp == d))])
    eligible = dict(
        host=[t for t in host_tics if len(sectors.get(t, [])) >= 2],
        fp=[t for t in only("FP") if t in sectors],
        fa=[t for t in only("FA") if t in sectors])
    eligible = {c: [int(t) for t in ts if t not in EXCLUDED] for c, ts in eligible.items()}
    rng = np.random.default_rng(seed)
    draw = {c: _split(rng, eligible[c], n, c) for c, n in (("host", n_hosts), ("fp", n_fp), ("fa", n_fa))}
    listed = set(known.tic)
    free = [int(t) for t in sectors if t not in listed and t not in EXCLUDED]
    perm = rng.permutation(np.array(sorted(free), dtype=np.int64))
    pool = [int(t) for t in perm[:min(len(perm), POOL_FACTOR * n_null)]]
    chosen_hosts = [int(t) for ts in draw["host"] for t in ts]
    params = catalogs.fetch_tic_params(pool + chosen_hosts)
    tmag = {int(t): m for t, m in zip(params.tic, params.tmag)}
    pool = [t for t in pool if math.isfinite(tmag.get(t, math.nan))]
    sets = {}
    for i, name in enumerate(("calib", "test")):
        host_tmag = np.array([tmag.get(int(t), math.nan) for t in draw["host"][i]], dtype=float)
        nulls = _pick_nulls(pool, tmag, host_tmag, n_null)
        pool = [t for t in pool if t not in nulls]
        sets[name] = {c: [int(t) for t in draw[c][i]] for c in draw} | {"null": nulls}

    root = config.DATA_DIR / "blindtest"
    toi_rows = known[toi]
    for name, cats in sets.items():
        tics = sorted(t for ts in cats.values() for t in ts)
        _write(root / name / "targets.csv", pd.DataFrame({
            "tic": tics, "sectors": [" ".join(map(str, pick_sectors(sectors[t], max_sectors))) for t in tics],
        }).to_csv(index=False))
        rows = []
        for cat, ts in cats.items():
            if cat == "null":
                rows.append(pd.DataFrame({"tic": ts, "category": cat}))
            else:
                r = toi_rows[toi_rows.tic.isin(ts)]
                rows.append(r.assign(category=cat))
        lab = pd.concat(rows, ignore_index=True).reindex(columns=LABEL_COLS).sort_values(
            "tic", kind="stable", ignore_index=True)
        _write(root / "labels" / f"{name}.csv", lab.to_csv(index=False))
    _write(root / "sample.json", json.dumps({
        "day": day, "seed": seed, "max_sectors": max_sectors,
        "counts": {s: {c: len(ts) for c, ts in cats.items()} for s, cats in sets.items()}}, indent=1))


# ---------------------------------------------------------------- run

def invert(star):
    """The star with its flux flipped about 1: transits become brightenings, which the search must not find."""
    return replace(star, flux=2 - star.flux, flat={w: 2 - f for w, f in star.flat.items()})


_flip = invert  # run_targets and run take an invert flag that shadows the function


@contextmanager
def _stage(times, name):
    start = time.perf_counter()
    try:
        yield
    except BaseException as e:
        e.stage = name
        raise
    finally:
        times[name] = times.get(name, 0.0) + time.perf_counter() - start


def _checks_for(star, cands, stellar):
    return {c.id: checks.run_checks(star, c, stellar, others=[o for o in cands if o is not c]) for c in cands}


def _json_row(row):
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}


def star_urls(targets) -> dict[int, list[str]]:
    """{tic: S3 URLs of its sectors}, from the manifest."""
    dup = sorted(int(t) for t, n in Counter(targets.tic).items() if n > 1)
    if dup:
        raise ValueError(f"duplicate TICs in targets: {dup}")
    files = pd.read_parquet(config.DATA_DIR / "manifest" / "files.parquet")
    name = {(int(t), int(s)): f for t, s, f in zip(files.tic, files.sector, files.filename)}
    urls = {}
    for tic, secs in zip(targets.tic, targets.sectors):
        missing = [s for s in secs if (int(tic), int(s)) not in name]
        if missing:
            raise ValueError(f"TIC {tic}: sectors {missing} are not in the manifest")
        urls[int(tic)] = [fetch.s3_url(int(tic), int(s), name[(int(tic), int(s))]) for s in secs]
    return urls


def error_row(tic, e) -> dict:
    return {"tic": tic, "stage": getattr(e, "stage", "unknown"), "error": f"{type(e).__name__}: {e}"}


def process_star(tic, paths, stellar, known, tces, invert=True) -> dict:
    """Prepare, search, check and label one star (and its flux-inverted copy): {cands, chk, nov, icands, ichk,
    timing}. A failing stage raises with .stage set."""
    times, icands, ichk = {}, [], {}
    with _stage(times, "prepare"):
        prepare.prepare_star(tic, paths)
        star = prepare.load_star(tic)
    with _stage(times, "search"):
        found = search.search_star(star)
    with _stage(times, "checks"):
        chk = _checks_for(star, found, stellar)
    with _stage(times, "novelty"):
        nov = {c.id: novelty.label(c, known, tces) for c in found}
    if invert:
        with _stage(times, "invert"):
            inv = _flip(star)
            icands = search.search_star(inv)
            ichk = _checks_for(inv, icands, stellar)
    timing = {"tic": tic, **{f"{s}_s": times.get(s, 0.0) for s in STAGES}, "total_s": sum(times.values())}
    return dict(cands=found, chk=chk, nov=nov, icands=icands, ichk=ichk, timing=timing)


def run_targets(targets, run_id, day, invert=True, set_name="adhoc", max_sectors=None) -> Path:
    """Run every stage on targets (columns tic, sectors as lists of ints) into DATA_DIR/runs/run_id.
    A star that raises is recorded in errors.jsonl and skipped. max_sectors only labels run.json."""
    run_dir = config.DATA_DIR / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    urls = star_urls(targets)
    fetch.download([u for us in urls.values() for u in us])
    known, tces = catalogs.load_known(day), catalogs.fetch_tces(day)
    tics = list(urls)
    params = catalogs.fetch_tic_params(tics)
    rows = {int(r["tic"]): r for r in params.to_dict("records")}
    cands, chk, nov, icands, ichk, timing, errors = [], {}, {}, [], {}, [], []
    for tic in tics:
        try:
            r = process_star(tic, [fetch.local_path(u) for u in urls[tic]], rows.get(tic), known, tces, invert)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:  # a Rust panic derives from BaseException
            errors.append(error_row(tic, e))
            print(f"TIC {tic}: {errors[-1]['stage']} failed, {errors[-1]['error']}")
            continue
        cands += r["cands"]
        chk |= r["chk"]
        nov |= r["nov"]
        icands += r["icands"]
        ichk |= r["ichk"]
        timing.append(r["timing"])

    search.write_candidates(run_dir, cands)
    checks.write_checks(run_dir, chk)
    novelty.write_labels(run_dir, nov)
    if invert:
        search.write_candidates(run_dir / "inverted", icands)
        checks.write_checks(run_dir / "inverted", ichk)
    _write(run_dir / "timing.csv", pd.DataFrame(timing, columns=TIMING_COLS).to_csv(index=False))
    _write(run_dir / "stellar.jsonl", "".join(
        json.dumps(_json_row({c: (rows[t][c] if t in rows else None) for c in catalogs.TIC_COLS}
                             | {"tic": t}), allow_nan=False) + "\n" for t in tics))
    if errors:
        _write(run_dir / "errors.jsonl", "".join(json.dumps(e) + "\n" for e in errors))
    _write(run_dir / "run.json", json.dumps({
        "catalog_day": day, "set_name": set_name, "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_stars": len(tics),
        "max_sectors": max_sectors or max((len(s) for s in targets.sectors), default=0), "invert": invert,
        "build_info": _core.build_info()}, indent=1))
    return run_dir


def run(set_name, run_id, invert=True) -> Path:
    """Blind run of a sample set: reads targets.csv and sample.json only, never the labels."""
    root = config.DATA_DIR / "blindtest"
    t = pd.read_csv(root / set_name / "targets.csv", dtype={"sectors": str})
    t["sectors"] = t.sectors.map(lambda s: [int(x) for x in s.split()])
    sample = json.loads((root / "sample.json").read_text())
    return run_targets(t, run_id, sample["day"], invert, set_name, sample["max_sectors"])


def latest_day() -> str:
    """The newest catalog snapshot directory name."""
    days = sorted(p.name for p in (config.DATA_DIR / "catalogs").glob("*") if p.is_dir())
    if not days:
        raise FileNotFoundError(f"no catalog snapshot under {config.DATA_DIR / 'catalogs'}")
    return days[-1]


def run_tics(tics, run_id=None, day=None, invert=True, max_sectors=6) -> Path:
    """Ad-hoc run on the given TICs, with sectors from the manifest."""
    day = day or latest_day()
    run_id = run_id or f"adhoc-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    table = star_table(pd.read_parquet(config.DATA_DIR / "manifest" / "files.parquet"))
    sectors = dict(zip(table.tic.astype(int), table.sectors))
    absent = [t for t in tics if int(t) not in sectors]
    if absent:
        raise ValueError(f"not in the manifest: {absent}")
    targets = pd.DataFrame({"tic": [int(t) for t in tics],
                            "sectors": [pick_sectors(sectors[int(t)], max_sectors) for t in tics]})
    return run_targets(targets, run_id, day, invert, "adhoc", max_sectors)


# ---------------------------------------------------------------- matching

def matches(P, true, tol=0.01) -> bool:
    """P equals the true period, twice it or half of it, within tol."""
    return any(abs(P / true - r) / r < tol for r in (1, 2, 0.5))


def epoch_match(t0, P, epoch, P_true, T14) -> bool:
    """t0 or t0 + P lies within T14 / 2 of a true transit (wrapped modulo P_true)."""
    return any(abs((t0 + j * P - epoch + P_true / 2) % P_true - P_true / 2) < 0.5 * T14 for j in (0, 1))


def single_match(t0, true_times, T14) -> bool:
    return len(true_times) > 0 and bool(np.min(np.abs(t0 - np.asarray(true_times))) < 0.5 * T14)


def true_times(star, epoch, period, T14) -> np.ndarray:
    """BTJD of the true transits (epoch + k P) that the star's good cadences cover by at least COVERAGE_MIN."""
    if not (math.isfinite(epoch) and math.isfinite(T14)) or star.time.size == 0:
        return np.array([])
    if has_period(period):
        ks = np.arange(math.ceil((star.time[0] - epoch) / period), math.floor((star.time[-1] - epoch) / period) + 1)
        cand = epoch + ks * period
    else:
        cand = np.array([epoch])
    good = star.time[star.good]
    n = np.searchsorted(good, cand + T14 / 2, side="left") - np.searchsorted(good, cand - T14 / 2, side="right")
    return cand[n >= search.COVERAGE_MIN * T14 / search.CADENCE_D]


def _hits(cand, row, star):
    """Does the candidate match the labelled object (a label row, epoch in BJD)?"""
    T14, P = row["duration_h"] / 24, row["period_d"]
    epoch = bjd_to_btjd(row["epoch_bjd"])
    if cand.kind == "periodic" and has_period(P):
        return bool(cand.period) and matches(cand.period, P) and epoch_match(cand.t0, cand.period, epoch, P, T14)
    times = true_times(star, epoch, P if has_period(P) else None, T14)
    return any(single_match(e.t0, times, T14) for e in cand.events or [cand])


def expected_snr(star, depth, T14, times) -> float:
    """depth / sigma_D(T14) * sqrt(n), with sigma_D the median local box-depth scatter at the true transits."""
    if len(times) == 0 or not (math.isfinite(depth) and math.isfinite(T14)):
        return math.nan
    w = next((w for w in config.WINDOWS_D if T14 <= w / 3), config.WINDOWS_D[-1])
    sig = [s for s in (search.local_sigma(star, w, t, T14) for t in times) if math.isfinite(s)]
    return depth / float(np.median(sig)) * math.sqrt(len(times)) if sig else math.nan


# ---------------------------------------------------------------- injections

INJ_COLS = ["inj_id", "tic", "period_d", "t0_btjd", "k", "b", "T14_d", "depth", "n_transits", "snr_target",
            "expected_snr", "found", "recovered", "matched", "n_false_alarms", "seconds"]


def inject(sectors, params) -> list:
    """Copies of the raw sectors with the transit model multiplied into pdcsap and sap."""
    out = []
    for s in sectors:
        m = fit.transit_model(s.time, params["k"], params["b"], params["t0"], params["T14"], params["period"])
        out.append(replace(s, pdcsap=s.pdcsap * m, sap=s.sap * m))
    return out


def _density(stellar) -> float:
    """Solar-unit stellar density: rho, else mass / rad**3, else 1."""
    ok = lambda x: x is not None and math.isfinite(x) and x > 0
    s = stellar or {}
    if ok(s.get("rho")):
        return float(s["rho"])
    if ok(s.get("mass")) and ok(s.get("rad")):
        return float(s["mass"]) / float(s["rad"]) ** 3
    return 1.0


def draw_injection(star, stellar, rng) -> dict:
    """One injection: P log-uniform 20-1000 d, b in [0, 0.9], target expected SNR 5-40, t0 with at least one
    covered transit. An attempt whose orbit lies inside the star (a/R <= 1) is discarded.
    RuntimeError after 100 attempts."""
    rho = _density(stellar)
    t_first = star.time[star.good][0]
    for _ in range(100):
        P = math.exp(rng.uniform(math.log(20), math.log(1000)))
        b = rng.uniform(0, 0.9)
        snr = rng.uniform(5, 40)
        aR = 215.03 * rho ** (1 / 3) * (P / 365.25) ** (2 / 3)
        if aR <= 1:
            continue
        T14 = (P / math.pi) * math.asin(min(1.0, math.sqrt(1 - b * b) / math.sqrt(aR * aR - b * b)))
        for _ in range(100):
            t0 = t_first + rng.uniform(0, P)
            times = true_times(star, t0, P, T14)
            unit = expected_snr(star, 1.0, T14, times)
            if len(times) and math.isfinite(unit):
                break
        else:
            continue
        k = math.sqrt(snr / unit)
        depth = 1 - fit.transit_model([t0], k, b, t0, T14, P)[0]
        return dict(t0=t0, period=P, k=k, b=b, T14=T14, depth=depth, n_transits=len(times), snr_target=snr,
                    expected_snr=expected_snr(star, depth, T14, times))
    raise RuntimeError("no injection with a covered transit in 100 attempts")


def _injection_report(run_id, rows, errors) -> str:
    fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
    lines = ["# Injection report: " + run_id, "", "## Recovery by expected SNR", "",
             "| SNR | injections | found | recovered |", "|---|---|---|---|"]
    for lo, hi in SNR_BINS:
        inb = [r for r in rows if lo <= r["expected_snr"] < hi]
        lines.append(f"| {f'{lo}+' if hi == math.inf else f'{lo}-{hi}'} | {len(inb)} | "
                     f"{fmt(_rate(sum(r['found'] for r in inb), len(inb)))} | "
                     f"{fmt(_rate(sum(r['recovered'] for r in inb), len(inb)))} |")
    n = len(rows)
    lines += ["", f"Overall over {n} injections: found {fmt(_rate(sum(r['found'] for r in rows), n))}, "
              f"recovered {fmt(_rate(sum(r['recovered'] for r in rows), n))}.", "",
              f"False alarms per injected star: {fmt(_rate(sum(r['n_false_alarms'] for r in rows), n))} "
              "(candidates that do not match the injection, verdict not fail).", "", "## Errors", ""]
    lines += [f"- TIC {e['tic']} {e['inj_id']} ({e['stage']}): {e['error']}" for e in errors] or ["none"]
    return "\n".join(lines) + "\n"


def inject_run(n=200, seed=20261223, run_id=None) -> Path:
    """Inject n transits into the calibration null stars, run search and checks on each, write the recovery."""
    run_id = run_id or f"inject-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    run_dir = config.DATA_DIR / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(run_dir)
    root = config.DATA_DIR / "blindtest"
    labels = pd.read_csv(root / "labels" / "calib.csv", keep_default_na=False, na_values=[""])
    nulls = sorted(int(t) for t in labels.tic[labels.category == "null"])
    targets = pd.read_csv(root / "calib" / "targets.csv", dtype={"sectors": str})
    targets = targets[targets.tic.isin(nulls)]
    targets["sectors"] = targets.sectors.map(lambda x: [int(v) for v in x.split()])
    urls = star_urls(targets)
    fetch.download([u for us in urls.values() for u in us])
    rows = {int(r["tic"]): r for r in catalogs.fetch_tic_params(nulls).to_dict("records")}
    rng = np.random.default_rng(seed)
    order = [int(t) for t in rng.permutation(nulls)]
    out, errors, i = [], [], 0
    for j, tic in enumerate(order):
        count = n // len(order) + (j < n % len(order))
        try:
            raw = [prepare.read_sector(fetch.local_path(u)) for u in urls[tic]]
            base = prepare.build_star(tic, raw)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:
            errors.append({"tic": tic, "inj_id": f"inj{i:04d}", "stage": "prepare", "error": f"{type(e).__name__}: {e}"})
            print(f"TIC {tic}: prepare failed, {errors[-1]['error']}")
            i += count
            continue
        for _ in range(count):
            inj_id, times, stellar = f"inj{i:04d}", {}, rows.get(tic)
            i += 1
            try:
                with _stage(times, "inject"):
                    p = draw_injection(base, stellar, rng)
                    star = prepare.build_star(tic, inject(raw, p))
                with _stage(times, "search"):
                    cands = search.search_star(star)
                with _stage(times, "checks"):
                    chk = _checks_for(star, cands, stellar)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:
                errors.append({"tic": tic, "inj_id": inj_id, "stage": getattr(e, "stage", "unknown"),
                               "error": f"{type(e).__name__}: {e}"})
                print(f"TIC {tic} {inj_id}: {errors[-1]['stage']} failed, {errors[-1]['error']}")
                continue
            truth = dict(duration_h=p["T14"] * 24, period_d=p["period"], epoch_bjd=btjd_to_bjd(p["t0"]))
            hit = [(c.id, checks.verdict(chk[c.id])) for c in cands if _hits(c, truth, star)]
            hit_ids = {x for x, _ in hit}
            search.write_candidates(run_dir / "inj" / inj_id, cands)
            checks.write_checks(run_dir / "inj" / inj_id, chk)
            out.append(dict(
                inj_id=inj_id, tic=tic, period_d=p["period"], t0_btjd=p["t0"], k=p["k"], b=p["b"], T14_d=p["T14"],
                depth=p["depth"], n_transits=p["n_transits"], snr_target=p["snr_target"],
                expected_snr=p["expected_snr"], found=bool(hit), recovered=any(v != "fail" for _, v in hit),
                matched=";".join(f"{x}:{v}" for x, v in hit),
                n_false_alarms=sum(c.id not in hit_ids and checks.verdict(chk[c.id]) != "fail" for c in cands),
                seconds=sum(times.values())))
    _write(run_dir / "injections.csv", pd.DataFrame(out, columns=INJ_COLS).to_csv(index=False))
    if errors:
        _write(run_dir / "errors.jsonl", "".join(json.dumps(e) + "\n" for e in errors))
    _write(run_dir / "report.md", _injection_report(run_id, out, errors))
    _write(run_dir / "run.json", json.dumps({
        "set_name": "calib-injections", "run_id": run_id, "seed": seed, "n": n,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "build_info": _core.build_info()}, indent=1))
    return run_dir


# ---------------------------------------------------------------- score

def _rate(num, den):
    return num / den if den else None


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _verdicts(run_dir):
    """{tic: [(candidate, verdict)]} of one candidates.jsonl / checks.jsonl pair."""
    v = {i: checks.verdict(r) for i, r in checks.read_checks(run_dir).items()}
    out = {}
    for c in search.read_candidates(run_dir):
        out.setdefault(c.tic, []).append((c, v[c.id]))
    return out


def score(set_name, run_id) -> dict:
    """Join the labels to a finished run, write runs/run_id/report.md and return the metrics."""
    run_dir = config.DATA_DIR / "runs" / run_id
    labels = pd.read_csv(config.DATA_DIR / "blindtest" / "labels" / f"{set_name}.csv",
                         keep_default_na=False, na_values=[""])  # the category "null" is not a missing value
    labels["disposition"] = labels.disposition.fillna("").astype(str).str.strip().str.upper()
    meta = json.loads((run_dir / "run.json").read_text())
    if meta.get("set_name") != set_name:
        raise ValueError(f"run {run_id} is a run of set {meta.get('set_name')!r}, not {set_name!r}")
    in_run = {int(r["tic"]) for r in _lines(run_dir / "stellar.jsonl")}
    missing = sorted(set(labels.tic.astype(int)) - in_run)
    if missing:
        raise ValueError(f"{len(missing)} label TICs are not in run {run_id}: {missing[:10]}")
    errors = _lines(run_dir / "errors.jsonl")
    failed = {int(e["tic"]) for e in errors}
    found = _verdicts(run_dir)
    inverted = _verdicts(run_dir / "inverted") if meta.get("invert") else None
    stars = {}

    def star_of(tic):
        if tic not in stars:
            stars[tic] = prepare.load_star(tic)
        return stars[tic]

    def match(row):
        """(candidate id, verdict) pairs on the row's star that match the row; none for an errored star."""
        if int(row["tic"]) in failed:
            return []
        return [(c.id, v) for c, v in found.get(int(row["tic"]), []) if _hits(c, row, star_of(int(row["tic"])))]

    planets, rejection = [], {"fp": [], "fa": []}
    for row in labels.to_dict("records"):
        m = match(row) if row["category"] != "null" else []
        if row["category"] == "host" and row["disposition"] in ("CP", "KP"):
            snr = math.nan
            if int(row["tic"]) not in failed and math.isfinite(row["epoch_bjd"]):
                T14 = row["duration_h"] / 24
                times = true_times(star_of(int(row["tic"])), bjd_to_btjd(row["epoch_bjd"]),
                                   row["period_d"] if has_period(row["period_d"]) else None, T14)
                snr = expected_snr(star_of(int(row["tic"])), row["depth_ppm"] * 1e-6, T14, times)
            planets.append(dict(row, snr=snr, found=bool(m), recovered=any(v != "fail" for _, v in m), cands=m))
        elif row["category"] in rejection:
            rejection[row["category"]].append(dict(row, cands=m, detected=bool(m),
                                                   rejected=bool(m) and all(v in ("fail", "flag") for _, v in m)))

    ran = lambda tics: [t for t in tics if t not in failed]
    null_tics = ran(labels.tic[labels.category == "null"].astype(int).unique())
    all_tics = ran(labels.tic.astype(int).unique())
    bad = lambda pairs: sum(v != "fail" for _, v in pairs)
    null_alarms = sum(bad(found.get(t, [])) for t in null_tics)
    inv_alarms = None if inverted is None else sum(bad(inverted.get(t, [])) for t in all_tics)
    big = [p for p in planets if p["snr"] >= 15]  # NaN compares False
    timing = pd.read_csv(run_dir / "timing.csv")
    stage_med = {s: float(timing[f"{s}_s"].median()) for s in STAGES} if len(timing) else {}
    det = {k: [r for r in rows if r["detected"]] for k, rows in rejection.items()}
    res = dict(
        recovery_all=_rate(sum(p["recovered"] for p in planets), len(planets)),
        recovery_snr15=_rate(sum(p["recovered"] for p in big), len(big)),
        found_all=_rate(sum(p["found"] for p in planets), len(planets)),
        found_snr15=_rate(sum(p["found"] for p in big), len(big)),
        n_planets=len(planets), n_planets_snr15=len(big),
        fp_rejection=_rate(sum(r["rejected"] for r in det["fp"]), len(det["fp"])),
        fa_rejection=_rate(sum(r["rejected"] for r in det["fa"]), len(det["fa"])),
        n_fp_detected=len(det["fp"]), n_fa_detected=len(det["fa"]),
        n_fp_undetected=len(rejection["fp"]) - len(det["fp"]), n_fa_undetected=len(rejection["fa"]) - len(det["fa"]),
        false_alarms_per_null_star=_rate(null_alarms, len(null_tics)),
        false_alarms_per_inverted_star=None if inv_alarms is None else _rate(inv_alarms, len(all_tics)),
        runtime_median_s=float(timing.total_s.median()) if len(timing) else None,
        runtime_p90_s=float(np.percentile(timing.total_s, 90)) if len(timing) else None,
        n_errors=len(errors))
    _write(run_dir / "report.md", _report(run_id, set_name, meta, res, planets, rejection, stage_med, errors))
    return res


def _report(run_id, set_name, meta, r, planets, rejection, stage_med, errors):
    def row(label, value, goal, op):
        if value is None:
            return f"| {label} | n/a | {op} {goal} | n/a |"
        met = value >= goal if op == ">=" else value <= goal
        return f"| {label} | {value:.3f} | {op} {goal} | {'met' if met else 'missed'} |"
    fmt = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4g}"
    out = [f"# Blind test report: {run_id}", "",
           f"Set {set_name}, catalog day {meta['catalog_day']}, scored {datetime.now(timezone.utc):%Y-%m-%d}.", "",
           "| target | measured | goal | status |", "|---|---|---|---|",
           row("recovery, expected SNR >= 15", r["recovery_snr15"], 0.90, ">="),
           row("FP rejection", r["fp_rejection"], 0.80, ">="),
           row("FA rejection", r["fa_rejection"], 0.80, ">="),
           row("false alarms per null star", r["false_alarms_per_null_star"], 0.05, "<="),
           row("false alarms per inverted star", r["false_alarms_per_inverted_star"], 0.05, "<="), "",
           f"Recovery overall {fmt(r['recovery_all'])} (found {fmt(r['found_all'])}) over {r['n_planets']} planets; "
           f"FP detected {r['n_fp_detected']}, undetected {r['n_fp_undetected']}; "
           f"FA detected {r['n_fa_detected']}, undetected {r['n_fa_undetected']}.", "",
           "## Recovery by expected SNR", "", "| SNR | recovered / planets |", "|---|---|"]
    for lo, hi in SNR_BINS:
        inb = [p for p in planets if lo <= p["snr"] < hi]
        out.append(f"| {f'{lo}+' if hi == math.inf else f'{lo}-{hi}'} | "
                   f"{sum(p['recovered'] for p in inb)} / {len(inb)} |")
    out.append(f"| n/a | {sum(p['recovered'] for p in planets if math.isnan(p['snr']))} / "
               f"{sum(math.isnan(p['snr']) for p in planets)} |")
    cands = lambda pairs: ", ".join(f"{i} ({v})" for i, v in pairs) or "none"
    out += ["", "## Planets", "", "| TIC | name | P (d) | depth (ppm) | expected SNR | found | recovered | candidates |",
            "|---|---|---|---|---|---|---|---|"]
    out += [f"| {p['tic']} | {p['name']} | {fmt(p['period_d'])} | {fmt(p['depth_ppm'])} | {fmt(p['snr'])} | "
            f"{p['found']} | {p['recovered']} | {cands(p['cands'])} |" for p in planets]
    for k, rows in rejection.items():
        out += ["", f"## {k.upper()} rows", "", "| TIC | name | outcome | candidates |", "|---|---|---|---|"]
        out += [f"| {x['tic']} | {x['name']} | "
                f"{'undetected' if not x['detected'] else 'rejected' if x['rejected'] else 'passed'} | "
                f"{cands(x['cands'])} |" for x in rows]
    out += ["", "## Runtime per star", "", f"median {fmt(r['runtime_median_s'])} s, 90th percentile "
            f"{fmt(r['runtime_p90_s'])} s; stage medians: " + (", ".join(f"{s} {v:.3g} s" for s, v in stage_med.items())
                                                              or "n/a"), "", "## Errors", ""]
    out += [f"- TIC {e['tic']} ({e['stage']}): {e['error']}" for e in errors] or ["none"]
    return "\n".join(out) + "\n"
