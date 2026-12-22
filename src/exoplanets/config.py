import os
from pathlib import Path

import numpy as np

# Modules must read config.DATA_DIR at call time, never copy it.
DATA_DIR = Path(os.environ.get("EXO_DATA", Path(__file__).resolve().parents[2] / "data")).resolve()

SEARCH_MASK = 29375
VETTING_MASK = 21183
BIT_MOMENTUM_DUMP = 32
BIT_SCATTERED_LIGHT = 4096
BTJD_OFFSET = 2457000.0
WINDOWS_D = (0.5, 1.0, 2.5, 3.5)
T0_STEP_D = 2 / 1440
P_MIN_D = 0.5
P_MAX_D = 40.0

TH = dict(
    mono_trigger=10.0,
    mono_candidate=15.0,
    duo_each=7.0,
    duo_combined=12.0,
    sde=9.0,
    periodic_snr=7.1,
    per_transit_snr=3.0,
    min_transits=3,
    alias_drop_snr=3.0,
)


def durations(window_d: float) -> np.ndarray:
    """Geometric duration grid from 0.04 d, ratio 1.1, up to window_d / 3."""
    n = int(np.floor(np.log((window_d / 3) / 0.04) / np.log(1.1) + 1e-9)) + 1
    return 0.04 * 1.1 ** np.arange(n)
