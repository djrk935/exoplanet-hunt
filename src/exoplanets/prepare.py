"""Prepare stage: read SPOC light curves, mask, normalise and detrend into one npz per star."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wotan
from astropy.io import fits

from . import config

_RAW = ("pdcsap", "pdcsap_err", "sap", "sap_bkg", "mom_centr1", "mom_centr2")
_COLS = dict(pdcsap="PDCSAP_FLUX", pdcsap_err="PDCSAP_FLUX_ERR", sap="SAP_FLUX", sap_bkg="SAP_BKG",
             mom_centr1="MOM_CENTR1", mom_centr2="MOM_CENTR2")


@dataclass
class SectorData:
    sector: int
    time: np.ndarray
    pdcsap: np.ndarray
    pdcsap_err: np.ndarray
    sap: np.ndarray
    sap_bkg: np.ndarray
    mom_centr1: np.ndarray
    mom_centr2: np.ndarray
    quality: np.ndarray
    crowdsap: float
    flfrcsap: float


@dataclass
class Star:
    """One star, all sectors concatenated, sorted by time, unique times.

    flux / flux_err: PDCSAP and its error divided by the per-sector median of good PDCSAP.
    sap, sap_bkg, mom_centr1, mom_centr2 are stored raw (un-normalised) for the vetting checks.
    flat[w] / flat_err[w]: biweight-detrended flux and error for window w, NaN where not good.
    meta: sectors, skipped_sectors (lists), skip_reasons, crowdsap, flfrcsap (dicts keyed by sector).
    """
    tic: int
    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    sector: np.ndarray
    quality: np.ndarray
    good: np.ndarray
    sap: np.ndarray
    sap_bkg: np.ndarray
    mom_centr1: np.ndarray
    mom_centr2: np.ndarray
    flat: dict
    flat_err: dict
    meta: dict


def read_sector(path: Path) -> SectorData:
    with fits.open(path) as hdul:
        d, h = hdul[1].data, hdul[1].header
        f64 = lambda name: np.asarray(d[name], dtype=np.float64)
        return SectorData(
            sector=int(hdul[0].header["SECTOR"]), time=f64("TIME"),
            quality=np.asarray(d["QUALITY"], dtype=np.int32),
            crowdsap=float(h["CROWDSAP"]), flfrcsap=float(h["FLFRCSAP"]),
            **{k: f64(c) for k, c in _COLS.items()},
        )


def _good(s: SectorData) -> np.ndarray:
    return (np.isfinite(s.time) & np.isfinite(s.pdcsap) & np.isfinite(s.pdcsap_err) & (s.pdcsap_err > 0)
            & ((s.quality & config.SEARCH_MASK) == 0))


def build_star(tic: int, sectors: list[SectorData]) -> Star:
    kept, skipped = [], {}
    for s in sectors:
        g = _good(s)
        med = np.median(s.pdcsap[g]) if g.any() else np.nan
        if med > 0:
            kept.append((s, med))
        else:  # a negative median would turn every dip into a bump (C3)
            skipped[s.sector] = "median good PDCSAP <= 0" if g.any() else "no good cadence"
    if not kept:
        raise ValueError(f"TIC {tic}: no usable sector (" + "; ".join(f"S{k}: {v}" for k, v in skipped.items()) + ")")

    parts = {k: [] for k in ("time", "flux", "flux_err", "sector", "quality", *_RAW[2:])}
    for s, med in kept:
        parts["time"].append(s.time)
        parts["flux"].append(s.pdcsap / med)
        parts["flux_err"].append(s.pdcsap_err / med)
        parts["sector"].append(np.full(s.time.size, s.sector, np.int16))
        parts["quality"].append(s.quality)
        for k in _RAW[2:]:
            parts[k].append(getattr(s, k))
    cat = {k: np.concatenate(v) for k, v in parts.items()}

    # stable sort so that "keep the first" of equal times follows input order
    order = np.argsort(cat["time"], kind="stable")
    order = order[np.isfinite(cat["time"][order])]
    t = cat["time"][order]
    order = order[np.concatenate(([True], np.diff(t) > 0))]
    cat = {k: v[order] for k, v in cat.items()}

    # good here equals the per-sector rule: finite time, finite PDCSAP, finite positive error, SEARCH_MASK clear
    good = (np.isfinite(cat["flux"]) & np.isfinite(cat["flux_err"]) & (cat["flux_err"] > 0)
            & ((cat["quality"] & config.SEARCH_MASK) == 0))
    flat, flat_err = {}, {}
    for w in config.WINDOWS_D:
        _, trend = wotan.flatten(cat["time"][good], cat["flux"][good], method="biweight", window_length=w,
                                 break_tolerance=w / 2, edge_cutoff=0, return_trend=True)
        f = np.full(good.size, np.nan)
        e = np.full(good.size, np.nan)
        f[good] = cat["flux"][good] / trend
        e[good] = cat["flux_err"][good] / trend
        flat[w], flat_err[w] = f, e
    meta = dict(sectors=[s.sector for s, _ in kept], skipped_sectors=list(skipped), skip_reasons=skipped,
                crowdsap={s.sector: s.crowdsap for s, _ in kept}, flfrcsap={s.sector: s.flfrcsap for s, _ in kept})
    return Star(tic=tic, good=good, flat=flat, flat_err=flat_err, meta=meta, **cat)


_F32 = ("flux", "flux_err", "sap", "sap_bkg", "mom_centr1", "mom_centr2")


def prepare_star(tic: int, paths: list[Path]) -> Path:
    star = build_star(tic, [read_sector(p) for p in paths])
    arrays = dict(time=star.time, good=star.good, quality=star.quality, sector=star.sector)
    arrays.update({k: getattr(star, k).astype(np.float32) for k in _F32})
    for w in config.WINDOWS_D:
        arrays[f"flat_{w}"] = star.flat[w].astype(np.float32)
        arrays[f"flat_err_{w}"] = star.flat_err[w].astype(np.float32)
    out = config.DATA_DIR / "derived" / "lc" / f"{tic}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with open(part, "wb") as f:  # a file object stops numpy appending ".npz"
        np.savez_compressed(f, meta=json.dumps(star.meta), **arrays)
    os.replace(part, out)
    return out


def load_star(tic: int) -> Star:
    with np.load(config.DATA_DIR / "derived" / "lc" / f"{tic}.npz") as z:
        a = {k: z[k] for k in z.files}
    meta = json.loads(str(a["meta"]))
    meta.setdefault("skip_reasons", {})  # stars prepared before the reasons were kept
    for k in ("crowdsap", "flfrcsap", "skip_reasons"):
        meta[k] = {int(s): v for s, v in meta[k].items()}
    f64 = lambda k: a[k].astype(np.float64)
    return Star(
        tic=tic, time=a["time"], good=a["good"], quality=a["quality"], sector=a["sector"],
        flat={w: f64(f"flat_{w}") for w in config.WINDOWS_D},
        flat_err={w: f64(f"flat_err_{w}") for w in config.WINDOWS_D},
        meta=meta, **{k: f64(k) for k in _F32},
    )
