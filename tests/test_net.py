import http.client
import ssl

import pytest

from exoplanets import net


def test_ssl_context_verifies():
    assert net.CONTEXT.verify_mode == ssl.CERT_REQUIRED and net.CONTEXT.check_hostname is True


@pytest.mark.network
def test_urlopen_archive_stsci_verifies():
    url = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_1_lc.sh"
    with net.urlopen(url, headers={"Range": "bytes=0-99"}) as r:
        assert r.status in (200, 206) and r.read(100).startswith(b"#!/bin/sh")


def test_download_file_checks_length(tmp_path, monkeypatch):
    class Resp:
        headers = {"Content-Length": "100"}

        def __init__(self):
            self.chunks = [b"x" * 10]

        def read(self, n):
            return self.chunks.pop() if self.chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(net, "urlopen", lambda url, timeout=60, headers=None: Resp())
    dest = tmp_path / "d" / "f.bin"
    with pytest.raises(http.client.IncompleteRead):
        net.download_file("http://h/f", dest)
    assert not dest.exists() and not list(tmp_path.rglob("*.part"))
