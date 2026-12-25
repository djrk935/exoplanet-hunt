import math
import re

from .config import BTJD_OFFSET

GAIA_OFFSET = 2455197.5  # Gaia DR3 times are BJD - 2455197.5


def btjd_to_bjd(t):
    return t + BTJD_OFFSET


def bjd_to_btjd(t):
    return t - BTJD_OFFSET


def gaia_to_bjd(t):
    return t + GAIA_OFFSET


def has_period(p) -> bool:
    return bool(p is not None and math.isfinite(p) and p > 0)


def parse_tic(x) -> int:
    if isinstance(x, str):
        x = re.sub(r"^\s*TIC[\s_-]*", "", x, flags=re.I).strip()
        return int(re.sub(r"\.0*$", "", x))  # catalog CSVs write "150428135.0"
    return int(x)
