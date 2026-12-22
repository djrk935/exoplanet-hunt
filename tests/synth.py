"""Synthetic SPOC-like light curves shared by the pipeline tests."""
from pathlib import Path

import numpy as np
from astropy.io import fits


def make_time(start_btjd, days=27.0, cadence=2 / 1440, gap_days=1.0):
    """One sector of 2-min cadences, with a gap of gap_days in the middle (the orbit gap)."""
    t = start_btjd + np.arange(0, days, cadence)
    mid = start_btjd + days / 2
    return t[(t < mid - gap_days / 2) | (t > mid + gap_days / 2)]


def box(time, t0, duration, depth):
    """Multiplicative dip model: 1 - depth inside [t0 - duration/2, t0 + duration/2], else 1."""
    return 1.0 - depth * (np.abs(time - t0) <= duration / 2)


def noisy_flux(time, level=5000.0, rel_noise=3e-4, seed=0):
    """Flat flux at `level` e/s with seeded gaussian noise."""
    return level * (1 + rel_noise * np.random.default_rng(seed).standard_normal(time.size))


def write_sector_fits(path, sector, time, pdcsap, pdcsap_err=None, sap=None, sap_bkg=None,
                      mom_centr1=None, mom_centr2=None, quality=None, crowdsap=1.0, flfrcsap=1.0):
    """Write a SPOC-like light-curve file (big-endian columns, SECTOR/CROWDSAP/FLFRCSAP keywords)."""
    n = time.size
    default = lambda v, x: np.full(n, x) if v is None else v
    cols = dict(
        TIME=(time, "D"),
        PDCSAP_FLUX=(pdcsap, "E"),
        PDCSAP_FLUX_ERR=(default(pdcsap_err, 1.5), "E"),
        SAP_FLUX=(pdcsap if sap is None else sap, "E"),
        SAP_BKG=(default(sap_bkg, 100.0), "E"),
        MOM_CENTR1=(default(mom_centr1, 10.0), "D"),
        MOM_CENTR2=(default(mom_centr2, 20.0), "D"),
        QUALITY=(default(quality, 0).astype(np.int32), "J"),
    )
    hdu = fits.BinTableHDU.from_columns([fits.Column(name=k, format=f, array=a) for k, (a, f) in cols.items()])
    hdu.header["CROWDSAP"] = crowdsap
    hdu.header["FLFRCSAP"] = flfrcsap
    primary = fits.PrimaryHDU()
    primary.header["SECTOR"] = sector
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary, hdu]).writeto(path, overwrite=True)
    return path
