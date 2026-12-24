"""The hunt command line: argument parsing and calls into the pipeline modules."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import _core, blindtest, catalogs, config, fetch, hunt, manifest, prepare
from .review import build as review_build, dossier, server


def parse_sectors(spec: str) -> list[int]:
    """'1-3,7' -> [1, 2, 3, 7]: comma-separated N or A-B (inclusive), sorted and unique."""
    out = set()
    for item in spec.split(","):
        a, sep, b = item.partition("-")
        if not (a.isdigit() and (not sep or b.isdigit())):
            raise ValueError(f"bad sector spec {item!r}: use N or A-B, comma-separated")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def _sectors_arg(spec):
    try:
        return parse_sectors(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def _run_dir(run: str) -> Path:
    d = config.DATA_DIR / "runs" / run
    return d if d.is_dir() else Path(run)


def _newest_run(set_name: str) -> str:
    found = []
    for f in (config.DATA_DIR / "runs").glob("*/run.json"):
        meta = json.loads(f.read_text())
        if meta.get("set_name") == set_name:
            found.append((meta["created_utc"], f.parent.name))
    if not found:
        raise FileNotFoundError(f"no run of set {set_name!r} under {config.DATA_DIR / 'runs'}")
    return max(found)[1]


def _star_urls(tics, max_sectors):
    table = manifest.star_table(pd.read_parquet(config.DATA_DIR / "manifest" / "files.parquet"))
    sectors = dict(zip(table.tic.astype(int), table.sectors))
    absent = [t for t in tics if t not in sectors]
    if absent:
        raise ValueError(f"not in the manifest: {absent}")
    pick = (lambda s: blindtest.pick_sectors(s, max_sectors)) if max_sectors else list
    return blindtest.star_urls(pd.DataFrame({"tic": tics, "sectors": [pick(sectors[t]) for t in tics]}))


def _parser():
    p = argparse.ArgumentParser(prog="hunt")
    sub = p.add_subparsers(dest="cmd", required=True)
    day = lambda s: s.add_argument("--day", help="catalog snapshot, YYYY-MM-DD")
    stars = lambda s: (s.add_argument("tics", nargs="+", type=int, metavar="TIC"),
                       s.add_argument("--max-sectors", type=int))
    day(sub.add_parser("catalogs", help="download the catalog snapshot and the TCE tables"))
    sub.add_parser("manifest", help="list the light-curve files of some sectors").add_argument(
        "--sectors", required=True, type=_sectors_arg, metavar="SPEC")
    stars(sub.add_parser("fetch", help="download the light curves of stars"))
    stars(sub.add_parser("prepare", help="download and prepare stars"))
    s = sub.add_parser("review", help="build the review pages and the dossiers of kept candidates")
    s.add_argument("run")
    s.add_argument("--dossiers-only", action="store_true", help="write the dossiers without rebuilding the pages")
    s = sub.add_parser("serve", help="serve the review pages and record decisions")
    s.add_argument("run")
    s.add_argument("--port", type=int, default=8765)
    h = sub.add_parser("hunt", help="pick multi-sector stars and run the pipeline on all their sectors").add_subparsers(
        dest="hunt", required=True)
    s = h.add_parser("select", help="draw the stars into DATA_DIR/hunt/targets.csv and estimate the download")
    s.add_argument("--min-sectors", type=int, default=10)
    s.add_argument("--max-tmag", type=float, default=13.0)
    s.add_argument("--limit", type=int, default=1000)
    s.add_argument("--seed", type=int, default=hunt.DEFAULT_SEED)
    s = h.add_parser("run", help="download and process the targets in batches; resumes the newest hunt run that still "
                     "has stars to do (never run, or errored), else starts a new one")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--run-id", help="resume, or start, the run with this id")
    g.add_argument("--new", action="store_true", help="start a new run even when an unfinished one exists")
    bt = sub.add_parser("blindtest").add_subparsers(dest="bt", required=True)
    s = bt.add_parser("build", help="draw the calib and test sets")
    day(s)
    s.add_argument("--seed", type=int, default=20261222)
    s = bt.add_parser("run", help="blind run of a set, or of chosen stars")
    s.add_argument("set", nargs="?", choices=["calib", "test"])
    s.add_argument("--tics", nargs="+", type=int)
    s.add_argument("--run-id")
    s.add_argument("--no-invert", action="store_true")
    day(s)
    s = bt.add_parser("score", help="score a finished run against the labels")
    s.add_argument("set", choices=["calib", "test"])
    s.add_argument("run", nargs="?")
    s = bt.add_parser("inject", help="inject transits into the calib null stars")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--seed", type=int, default=20261223)
    s.add_argument("--run-id")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    a = parser.parse_args(argv)
    if a.cmd == "blindtest" and a.bt == "run" and (a.set is None) == (a.tics is None):
        parser.error("give exactly one of SET and --tics")
    if a.cmd == "blindtest" and a.bt == "score":
        runs = (config.DATA_DIR / "runs").resolve()
        if a.run and (Path(a.run) if Path(a.run).is_absolute() or len(Path(a.run).parts) > 1 else runs / a.run
                      ).resolve().parent != runs:
            parser.error(f"RUN must be a run directory directly inside {config.DATA_DIR / 'runs'}")
        a.run = Path(a.run).resolve().name if a.run else _newest_run(a.set)
    if _core.build_info()["debug"]:
        print("refusing to run: the Rust extension is a debug build; rebuild it in release mode", file=sys.stderr)
        return 2
    stamp = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    if a.cmd == "catalogs":
        day = a.day or f"{datetime.now(timezone.utc):%Y-%m-%d}"
        print(catalogs.fetch_catalogs(day))
        print(catalogs.fetch_tces(day))
    elif a.cmd == "manifest":
        files = manifest.build_manifest(a.sectors)
        print(f"{len(files)} files, {files.tic.nunique()} stars")
    elif a.cmd in ("fetch", "prepare"):
        by_tic = _star_urls(a.tics, a.max_sectors)
        fetch.download([u for us in by_tic.values() for u in us])
        if a.cmd == "fetch":
            print(f"{sum(map(len, by_tic.values()))} files")
        for tic, us in by_tic.items() if a.cmd == "prepare" else ():
            print(prepare.prepare_star(tic, [fetch.local_path(u) for u in us]))
    elif a.cmd == "review":
        run_dir = _run_dir(a.run)
        if not a.dossiers_only:
            print(review_build.build_review(run_dir))
        f, failed = run_dir / "decisions.json", 0
        for cid, d in (json.loads(f.read_text()) if f.exists() else {}).items():
            if d.get("verdict") == "keep":
                try:
                    print(dossier.write_dossier(run_dir, cid))
                except Exception as e:  # one dossier's failure must not stop the others
                    failed += 1
                    print(f"{cid}: dossier not written, {type(e).__name__}: {e}", file=sys.stderr)
        if failed:
            sys.exit(f"{failed} dossier(s) not written")
    elif a.cmd == "serve":
        server.serve(_run_dir(a.run), a.port)
    elif a.cmd == "hunt" and a.hunt == "select":
        r = hunt.select(min_sectors=a.min_sectors, max_tmag=a.max_tmag, limit=a.limit, seed=a.seed)
        print(f"{r['n_stars']} stars, {r['n_files']} files, about {r['gb']:.1f} GB to download")
    elif a.cmd == "hunt":
        print(hunt.run(run_id=a.run_id, new=a.new))
    elif a.bt == "build":
        blindtest.build_sample(a.day or blindtest.latest_day(), seed=a.seed)
    elif a.bt == "run":
        run_id = a.run_id or f"{a.set or 'adhoc'}-{stamp}"
        if a.set:
            print(blindtest.run(a.set, run_id, not a.no_invert))
        else:
            print(blindtest.run_tics(a.tics, run_id, a.day, not a.no_invert))
    elif a.bt == "score":
        blindtest.score(a.set, a.run)
        print((config.DATA_DIR / "runs" / a.run / "report.md").read_text().split("\n## ")[0])
    else:
        print(blindtest.inject_run(a.n, a.seed, a.run_id))
    return 0
