import pytest

import exoplanets.config as config

REAL_DATA_DIR = config.DATA_DIR


@pytest.fixture(autouse=True)
def _isolated_data_root(request, tmp_path, monkeypatch):
    """Keep every non-network test out of the real data root (a module fixture that already moved it is left alone)."""
    if request.node.get_closest_marker("network") is None and config.DATA_DIR == REAL_DATA_DIR:
        monkeypatch.setattr(config, "DATA_DIR", tmp_path)


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return tmp_path
