"""Python entry points to the Rust kernels in exoplanets._core."""
import numpy as np

from exoplanets import _core, config


def _usable(t, x, ivar):
    """t, x and ivar as float64, masked values as NaN, keeping the cadences where all three are finite
    and ivar > 0."""
    t, x, ivar = (np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan) for a in (t, x, ivar))
    keep = np.isfinite(t) & np.isfinite(x) & np.isfinite(ivar) & (ivar > 0)
    return t[keep], x[keep], ivar[keep]


def single_box_search(t, r, ivar, durations, t0_step=config.T0_STEP_D, min_points=10):
    """Best box per t0 over durations, as refsearch.single_box_reference defines it.

    Masked values become NaN, and cadences with a non-finite t, r or ivar, or ivar <= 0, carry
    no weight and are dropped. t is not sorted here: unsorted input raises ValueError.
    """
    return _core.single_box_search(*_usable(t, r, ivar), np.ascontiguousarray(durations, dtype=np.float64),
                                   t0_step, min_points)


def bls(t, y, ivar, periods, durations, oversample=10):
    """BLS periodogram over periods: astropy's BoxLeastSquares(t, y, ivar**-0.5).power(periods, durations,
    objective="likelihood", method="fast", oversample=oversample), as a dict of arrays.

    Masked values become NaN, and cadences with a non-finite t, y or ivar, or ivar <= 0, are dropped.
    t need not be sorted.
    """
    periods, durations = (np.ascontiguousarray(x, dtype=np.float64) for x in (periods, durations))
    return _core.bls(*_usable(t, y, ivar), periods, durations, oversample)
