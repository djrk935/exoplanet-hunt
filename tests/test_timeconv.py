import numpy as np
import pytest

from exoplanets import config
from exoplanets.config import durations
from exoplanets.timeconv import bjd_to_btjd, btjd_to_bjd, gaia_to_bjd, has_period, parse_tic


def test_durations():
    d = durations(3.5)
    assert d[0] == 0.04 and d[-1] <= 3.5 / 3 and np.allclose(d[1:] / d[:-1], 1.1)
    assert d[-1] * 1.1 > 3.5 / 3


def test_time_roundtrip():
    assert btjd_to_bjd(1000.0) == 2458000.0 and bjd_to_btjd(2458000.0) == 1000.0
    assert gaia_to_bjd(2000.0) == 2457197.5


@pytest.mark.parametrize("p,ok", [(0.0, False), (float("nan"), False), (None, False), (3.2, True), (-1, False)])
def test_has_period(p, ok):
    assert has_period(p) is ok


@pytest.mark.parametrize("x", ["TIC 150428135", "150428135", 150428135, 150428135.0])
def test_parse_tic(x):
    assert parse_tic(x) == 150428135


def test_config_constants():
    assert (config.SEARCH_MASK, config.VETTING_MASK) == (29375, 21183)
    assert (config.BIT_MOMENTUM_DUMP, config.BIT_SCATTERED_LIGHT) == (32, 4096)
    assert config.WINDOWS_D == (0.5, 1.0, 2.5, 3.5)
    assert config.T0_STEP_D == 2 / 1440 and (config.P_MIN_D, config.P_MAX_D) == (0.5, 40.0)
    assert config.TH["min_transits"] == 3


def test_tmp_data_fixture(tmp_data):
    assert config.DATA_DIR == tmp_data
