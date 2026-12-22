def test_core_is_release_build():
    from exoplanets import _core

    info = _core.build_info()
    assert info["debug"] is False
    assert isinstance(info["version"], str) and info["version"]
