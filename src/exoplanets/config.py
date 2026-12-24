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
    # Task 13 calibration (calib-perm-20261224, inject-perm-20261224): lowest cut with FA <= 0.04 (R49 re-grid)
    mono_candidate=10.5,
    duo_each=7.0,
    # Task 13 calibration (calib-perm-20261224, inject-perm-20261224): never binds next to duo_each, as hypot(7, 7) is
    # 9.9; 10.0 ties, 10.5 loses a calib planet (overall, not at SNR >= 15), 11.0 removes the last null FA but loses an
    # injection and an SNR >= 15 calib planet
    duo_combined=9.8,
    sde=9.0,
    periodic_snr=7.1,
    per_transit_snr=3.0,
    min_transits=3,
    alias_drop_snr=3.0,
    # vetting checks (Task 9); Task 13 calibrated the ones noted and kept the rest; all frozen since the blind test
    chk_edge_t14=2.0,
    chk_edge_coverage=0.75,
    chk_edge_share=0.5,
    # Task 13 calibration (calib-perm-20261224, inject-perm-20261224): fails 53 of 82 FAs, 6 of 94 recovered injections
    chk_edge_fail_t14=0.25,  # gap_edge fails by distance within this many T14; 0 keeps it flag-only
    chk_dump_t14=1.0,
    chk_bkg_sigma=3.0,
    chk_bkg_frac=0.3,
    chk_shape_box_dchi2=3.0,
    chk_shape_step_dbic=10.0,
    chk_size_rp_fail=22.0,
    chk_size_rp_flag=8.0,
    chk_size_kb_fail=1.5,
    chk_size_kb_flag=1.0,
    chk_size_crowd=0.8,
    chk_size_dchi2=9.0,
    chk_density_q=0.6,
    chk_density_dchi2=9.0,
    chk_density_short=8.0,
    # Task 13 calibration (calib-perm-20261224, inject-perm-20261224): R49, fixed by geometry, not tuned
    chk_density_max_duty=1 / 3,  # D/P > 1/3 needs a/R* < 1.155 (1 + k) at b = 0: an orbit skimming the star
    chk_centroid_S=3.0,
    chk_centroid_flag_arcsec=10.5,
    chk_centroid_fail_arcsec=np.inf,  # centroid flags only in v1 (R34); Task 13 left the fail cut off
    chk_odd_even_z=3.0,
    chk_odd_even_fail_z=5.0,
    chk_duo_depth_sys=0.05,
    chk_sec_snr=3.0,
    chk_sec_depth=0.1,
    chk_sec_any_snr=7.0,
    # Task 13 calibration (calib-perm-20261224, inject-perm-20261224): fails 16 of 82 FAs (3 periodic), no planet.
    # R51: at z = 0 consistent() is the strict test corr * dp <= d <= dp (chk_sec_consistent_sys is inert), so a mono
    # or duo fails on any other significant unexplained dip outside that range: a uniqueness test
    chk_sec_consistent_z=0.0,
    chk_sec_consistent_sys=0.05,
    chk_sec_albedo=1.0,
    chk_sec_albedo_thermal=1.5,
)


def durations(window_d: float) -> np.ndarray:
    """Geometric duration grid from 0.04 d, ratio 1.1, up to window_d / 3."""
    n = int(np.floor(np.log((window_d / 3) / 0.04) / np.log(1.1) + 1e-9)) + 1
    return 0.04 * 1.1 ** np.arange(n)
