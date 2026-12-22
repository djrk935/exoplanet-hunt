"""Python entry points to the Rust kernels in exoplanets._core."""
import numpy as np

from exoplanets import _core, config


def single_box_search(t, r, ivar, durations, t0_step=config.T0_STEP_D, min_points=10):
    """Best box per t0 over durations, as refsearch.single_box_reference defines it.

    Masked values become NaN, and cadences with a non-finite t, r or ivar, or ivar <= 0, carry
    no weight and are dropped. t is not sorted here: unsorted input raises ValueError.
    """
    t, r, ivar = (np.ma.filled(np.ma.asarray(x, dtype=np.float64), np.nan) for x in (t, r, ivar))
    keep = np.isfinite(t) & np.isfinite(r) & np.isfinite(ivar) & (ivar > 0)
    return _core.single_box_search(t[keep], r[keep], ivar[keep],
                                   np.ascontiguousarray(durations, dtype=np.float64), t0_step, min_points)
