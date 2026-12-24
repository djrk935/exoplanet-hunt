"""The hunt: draw multi-sector stars from the manifest, run the pipeline on all their sectors in durable batches."""
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from . import _core, blindtest, catalogs, checks, config, fetch, manifest, novelty, search

DEFAULT_SEED = 20261224
BATCH = 25  # stars downloaded and processed per step (about 1 GB at 20 sectors each)
DEFAULT_FILE_MB = 2.0  # mean SPOC 2-min file when none are on disk to measure
DERIVED_PER_RAW = 0.37  # prepared npz bytes per raw FITS byte, measured on the 385 blind-test stars (929 MB / 2.5 GB)


def _file_bytes() -> float:
    sizes = [p.stat().st_size for p in (config.DATA_DIR / "raw").rglob("*.fits")]
    return sum(sizes) / len(sizes) if sizes else DEFAULT_FILE_MB * 1e6


def select(min_sectors=10, max_tmag=13.0, limit=1000, seed=DEFAULT_SEED) -> dict:
    """Write DATA_DIR/hunt/targets.csv (tic, sectors, tmag, n_sectors): a seeded random draw of `limit` stars with
    at least min_sectors sectors and Tmag <= max_tmag. TIC parameters are fetched only for stars passing the
    sector cut. The manifest is rebuilt for sectors 1-109 first. Returns {n_stars, n_files, gb}, gb being the estimated download."""
    manifest.build_manifest(range(1, 110))  # sectors 1-109; cached scripts are reused, a 404 sector is skipped
    stars = manifest.star_table(pd.read_parquet(config.DATA_DIR / "manifest" / "files.parquet"))
    stars = stars[stars.n_sectors >= min_sectors]
    tmag = catalogs.fetch_tic_params(list(stars.tic)).set_index("tic").tmag
    stars = stars.assign(tmag=stars.tic.map(tmag))
    stars = stars[stars.tmag <= max_tmag].sort_values("tic", ignore_index=True)  # NaN Tmag fails the cut
    pick = np.sort(np.random.default_rng(seed).choice(len(stars), min(limit, len(stars)), replace=False))
    t = stars.iloc[pick]
    out = config.DATA_DIR / "hunt" / "targets.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tic": t.tic, "sectors": t.sectors.map(lambda s: " ".join(map(str, s))), "tmag": t.tmag,
                  "n_sectors": t.n_sectors}).to_csv(out, index=False)
    n_files = int(t.n_sectors.sum())
    return {"n_stars": len(t), "n_files": n_files, "gb": n_files * _file_bytes() / 1e9}


# ---------------------------------------------------------------- run

def _targets(run_dir: Path) -> pd.DataFrame:
    """The run's targets: its own copy of targets.csv once it has started, else DATA_DIR/hunt/targets.csv."""
    copy = run_dir / "targets.csv"
    t = pd.read_csv(copy if copy.exists() else config.DATA_DIR / "hunt" / "targets.csv", dtype={"sectors": str})
    t["sectors"] = t.sectors.map(lambda s: [int(x) for x in s.split()])
    return t


def _commit(shard: Path, tic, result, error, stellar) -> None:
    """Write one star's results into stars/{tic}/; the final rename is the star's done marker."""
    tmp = shard.with_name(f".{tic}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(shard, ignore_errors=True)  # a retried star replaces its errored shard
    tmp.mkdir(parents=True)
    if result:
        search.write_candidates(tmp, result["cands"])
        checks.write_checks(tmp, result["chk"])
        novelty.write_labels(tmp, result["nov"])
    stellar = blindtest._json_row({c: stellar.get(c) for c in catalogs.TIC_COLS} | {"tic": tic})
    meta = {"tic": tic, "error": error, "timing": result and result["timing"], "stellar": stellar}
    (tmp / "meta.json").write_text(json.dumps(meta, allow_nan=False))
    os.replace(tmp, shard)


def _merge(run_dir: Path, tics) -> None:
    """Rewrite the run-level files from the finished stars' shards, in target order, each file atomically."""
    texts = {f: [] for f in ("candidates.jsonl", "checks.jsonl", "novelty.jsonl", "stellar.jsonl", "errors.jsonl")}
    timing = []
    for tic in tics:
        shard = run_dir / "stars" / str(tic)
        if not shard.is_dir():
            continue
        meta = json.loads((shard / "meta.json").read_text())
        for f in ("candidates.jsonl", "checks.jsonl", "novelty.jsonl"):
            if (shard / f).exists():
                texts[f].append((shard / f).read_text())
        texts["stellar.jsonl"].append(json.dumps(meta["stellar"], allow_nan=False) + "\n")
        if meta["error"]:
            texts["errors.jsonl"].append(json.dumps(meta["error"]) + "\n")
        if meta["timing"]:
            timing.append(meta["timing"])
    for f, parts in texts.items():
        if parts or f != "errors.jsonl":
            blindtest._write(run_dir / f, "".join(parts))
        else:
            (run_dir / f).unlink(missing_ok=True)
    blindtest._write(run_dir / "timing.csv",
                     pd.DataFrame(timing, columns=blindtest.TIMING_COLS).to_csv(index=False))


def _failed(shard: Path) -> bool:
    """True when the star still has to run: no shard yet, or a shard that records an error."""
    return not shard.is_dir() or json.loads((shard / "meta.json").read_text())["error"] is not None


def _permanent(e) -> bool:
    return isinstance(e, HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429)


def _retry_by_default(shard: Path) -> bool:
    """True when a bare `hunt run` should come back for the star: _failed, but not for a permanent download error
    (the only download error a shard records), which would keep its run unfinished for good; --run-id retries it."""
    if not shard.is_dir():
        return True
    error = json.loads((shard / "meta.json").read_text())["error"]
    return error is not None and error.get("stage") != "download"


def _unfinished() -> str | None:
    """The id of the newest hunt run that still has a star to do (never run, or errored other than by a permanent
    download error), else None."""
    found = []
    for f in (config.DATA_DIR / "runs").glob("*/run.json"):
        meta = json.loads(f.read_text())
        if meta.get("set_name") == "hunt":
            found.append((meta["created_utc"], f.parent.name))
    for _, name in sorted(found, reverse=True):
        d = config.DATA_DIR / "runs" / name
        if any(_retry_by_default(d / "stars" / str(t)) for t in _targets(d).tic):
            return name
    return None


def _check_space(urls) -> None:
    """Raise OSError when the free space under DATA_DIR is short of the raw files still to download plus the
    prepared light curves of these stars (urls: one list of URLs per star)."""
    files = [u for us in urls for u in us]
    need = _file_bytes() * (sum(not fetch.local_path(u).exists() for u in files) + DERIVED_PER_RAW * len(files))
    free = shutil.disk_usage(config.DATA_DIR).free
    if need > free:
        raise OSError(f"about {need / 1e9:.1f} GB needed under {config.DATA_DIR} for the raw files still to download "
                      f"and the prepared light curves, {free / 1e9:.1f} GB free")


def run(run_id=None, batch=BATCH, new=False) -> Path:
    """Run every stage on the hunt targets, all sectors, no flux inversion, into DATA_DIR/runs/run_id (set name
    "hunt"), and return the run folder. Without run_id it resumes the newest hunt run that still has a star to do,
    or starts a fresh one when there is none or `new` is set. A run copies DATA_DIR/hunt/targets.csv at its first
    start and a resume reads that copy, so a later select never changes it. The run folder is printed before the
    first batch, then one line per star; the run stops before downloading when the disk is short (_check_space).
    Stars are downloaded and processed `batch` at a time. Each finished star is saved as stars/{tic}/ and the
    run-level files are rewritten from the saved stars after every batch and on interruption, so a resume skips
    finished stars and completes the run. A star that raises is recorded in errors.jsonl; a resume retries it. A
    permanent download error (HTTP 4xx other than 408/429) is that star's error (stage "download"); any other
    download failure stops the run, and a resume retries it."""
    runs = config.DATA_DIR / "runs"
    if run_id is None and not new:
        run_id = _unfinished()
    if run_id is None:
        base = run_id = f"hunt-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
        k = 1
        while (runs / run_id).exists():  # a fresh run never resumes another started in the same second
            k += 1
            run_id = f"{base}-{k}"
    run_dir = runs / run_id
    meta_path = run_dir / "run.json"
    if run_dir.exists() and (not meta_path.exists() or json.loads(meta_path.read_text()).get("set_name") != "hunt"):
        raise FileExistsError(run_dir)
    resumed = meta_path.exists()
    targets = _targets(run_dir)
    urls = blindtest.star_urls(targets)
    tics = list(urls)
    if resumed:
        day = json.loads(meta_path.read_text())["catalog_day"]
    else:
        day = blindtest.latest_day()
        blindtest._write(meta_path, json.dumps({
            "catalog_day": day, "set_name": "hunt", "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_stars": len(tics),
            "max_sectors": max((len(s) for s in targets.sectors), default=0), "invert": False,
            "build_info": _core.build_info()}, indent=1))
    if not (run_dir / "targets.csv").exists():
        blindtest._write(run_dir / "targets.csv", (config.DATA_DIR / "hunt" / "targets.csv").read_text())
    stars = run_dir / "stars"
    stars.mkdir(exist_ok=True)
    todo = [t for t in tics if _failed(stars / str(t))]
    print(f"{'resuming' if resumed else 'starting'} hunt run {run_dir}: {len(todo)} of {len(tics)} stars to do",
          flush=True)
    _check_space([urls[t] for t in todo])
    known, tces = catalogs.load_known(day), catalogs.fetch_tces(day)
    rows = {int(r["tic"]): r for r in catalogs.fetch_tic_params(tics).to_dict("records")}
    done = 0
    try:
        for i in range(0, len(todo), batch):
            part = todo[i : i + batch]
            try:
                fetch.download([u for t in part for u in urls[t]])
                batch_ok = True
            except Exception:
                batch_ok = False  # find the failing star below, one star at a time
            for tic in part:
                start, result, error = time.monotonic(), None, None
                try:
                    if not batch_ok:
                        fetch.download(urls[tic])
                except Exception as e:
                    if not _permanent(e):
                        raise  # transient: stop the run, a re-run retries
                    e.stage = "download"
                    error = blindtest.error_row(tic, e)
                if error is None:
                    try:
                        result = blindtest.process_star(tic, [fetch.local_path(u) for u in urls[tic]], rows.get(tic),
                                                        known, tces, invert=False)
                    except (KeyboardInterrupt, SystemExit):
                        raise
                    except BaseException as e:  # a Rust panic derives from BaseException
                        error = blindtest.error_row(tic, e)
                _commit(stars / str(tic), tic, result, error, rows.get(tic) or {})
                done += 1
                what = f"{len(result['cands'])} candidates" if result else f"{error['stage']} failed: {error['error']}"
                print(f"[{done}/{len(todo)}] TIC {tic}: {len(urls[tic])} sectors, {time.monotonic() - start:.0f} s, "
                      f"{what}", flush=True)
            _merge(run_dir, tics)
    finally:
        _merge(run_dir, tics)
    return run_dir
