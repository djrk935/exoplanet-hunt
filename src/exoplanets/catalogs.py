"""Reference catalogs (TOI, CTOI, NASA archive, TCEs) and TIC stellar parameters."""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import warnings
from urllib.parse import urljoin

import numpy as np
import pandas as pd
from astroquery.mast import Catalogs

from . import config
from .net import download_file as _download
from .timeconv import btjd_to_bjd, has_period, parse_tic

URLS = {
    "toi": "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv",
    "ctoi": "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv",
    "pscomppars": "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+tic_id,pl_name,pl_orbper,"
    "pl_tranmid,pl_trandur,pl_trandep,tran_flag,pl_orbpererr1,pl_tranmiderr1+from+pscomppars+where+tic_id+is+not+null"
    "&format=csv",
}
TCE_PAGE = "https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_tce.html"
KNOWN_COLS = ["tic", "source", "name", "period_d", "epoch_bjd", "duration_h", "depth_ppm", "disposition",
              "period_err_d", "epoch_err_d"]
TIC_COLS = ["tic", "rad", "mass", "rho", "teff", "tmag", "contratio", "lumclass"]


def fetch_catalogs(day: str) -> Path:
    d = config.DATA_DIR / "catalogs" / day
    for name, url in URLS.items():
        if not (d / f"{name}.csv").exists():
            _download(url, d / f"{name}.csv")
    return d


def _period(s: pd.Series) -> pd.Series:
    return s.astype(float).where([has_period(p) for p in s.astype(float)])


def _frame(df, source, name, period, epoch, dur, depth, disp, period_err, epoch_err, depth_scale=1.0) -> pd.DataFrame:
    n = len(df)
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c else pd.Series(np.nan, index=df.index)
    # timing errors are optional (archive snapshots fetched before the query asked for them lack the columns), but a
    # missing one turns off the timing-error widening for the whole source, so it is said aloud
    def err(c):
        if c not in df.columns:
            warnings.warn(f"{source} catalog has no column {c!r}: its timing errors count as 0", stacklevel=3)
            return num(None)
        return num(c)
    return pd.DataFrame({
        "tic": df["TIC ID" if source != "archive" else "tic_id"].map(parse_tic).astype(np.int64),
        "source": [source] * n,
        "name": name,
        "period_d": _period(num(period)),
        "epoch_bjd": num(epoch),
        "duration_h": num(dur),
        "depth_ppm": num(depth) * depth_scale,
        "disposition": disp,
        "period_err_d": err(period_err),
        "epoch_err_d": err(epoch_err),
    })


def load_known(day: str, root: Path | None = None) -> pd.DataFrame:
    d = (root or config.DATA_DIR) / "catalogs" / day
    toi = pd.read_csv(d / "toi.csv")
    ctoi = pd.read_csv(d / "ctoi.csv")
    arc = pd.read_csv(d / "pscomppars.csv")
    toi_name = toi["Planet Name"].where(toi["Planet Name"].notna(), "TOI-" + toi["TOI"].astype(str))
    ctoi_disp = ctoi["TFOPWG Disposition"].fillna(ctoi["User Disposition"])
    parts = [
        _frame(toi, "toi", toi_name, "Period (days)", "Epoch (BJD)", "Duration (hours)", "Depth (ppm)",
               toi["TFOPWG Disposition"].fillna(""), "Period (days) err", "Epoch (BJD) err"),
        _frame(ctoi, "ctoi", ctoi["CTOI"].astype(str), "Period (days)", "Transit Epoch (BJD)", "Duration (hrs)",
               "Depth ppm", ctoi_disp.fillna(""), "Period (days) Error", "Transit Epoch (BJD) err"),
        # pl_trandep is in percent
        _frame(arc, "archive", arc["pl_name"], "pl_orbper", "pl_tranmid", "pl_trandur", "pl_trandep", "confirmed",
               "pl_orbpererr1", "pl_tranmiderr1", depth_scale=1e4),
    ]
    return pd.concat(parts, ignore_index=True)[KNOWN_COLS]


def fetch_tic_params(tics: list[int]) -> pd.DataFrame:
    path = config.DATA_DIR / "catalogs" / "tic_params.parquet"
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=TIC_COLS).astype({"tic": np.int64})
    want = sorted({int(t) for t in tics})
    have = set(cache.tic)
    todo = [t for t in want if t not in have]
    for i in range(0, len(todo), 500):
        t = Catalogs.query_criteria(catalog="Tic", ID=todo[i : i + 500])
        df = t.to_pandas()  # masked values become NaN
        df = df.rename(columns={"ID": "tic", "Teff": "teff", "Tmag": "tmag"})[TIC_COLS]
        df["tic"] = df["tic"].astype(np.int64)
        cache = pd.concat(([cache] if len(cache) else []) + [df], ignore_index=True).drop_duplicates("tic", keep="last")
        path.parent.mkdir(parents=True, exist_ok=True)
        cache.to_parquet(path)  # saved per batch: a failure at batch 50 keeps batches 1-49
    return cache[cache.tic.isin(want)].reset_index(drop=True)


def fetch_tces(day: str) -> pd.DataFrame:
    d = config.DATA_DIR / "catalogs" / day / "tce"
    page = d / "index.html"
    if not page.exists():
        _download(TCE_PAGE, page)
    links = list(dict.fromkeys(re.findall(r'href="([^"]*tcestats\.csv)"', page.read_text())))
    if not links:
        page.unlink()  # do not keep a bad page cached
        raise RuntimeError(f"no tcestats.csv links found on {TCE_PAGE}")
    jobs = [(urljoin(TCE_PAGE, h), d / h.rsplit("/", 1)[-1]) for h in links]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: None if j[1].exists() else _download(*j), jobs))
    cols = ["ticid", "tce_period", "tce_time0bt", "tce_duration", "tce_depth"]
    out = []
    for _, f in jobs:
        df = pd.read_csv(f, comment="#", usecols=cols)
        out.append(pd.DataFrame({
            "tic": df.ticid.astype(np.int64), "period_d": df.tce_period,
            "epoch_bjd": btjd_to_bjd(df.tce_time0bt), "duration_h": df.tce_duration, "source_file": f.name,
        }))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["tic", "period_d", "epoch_bjd", "duration_h", "source_file"])
