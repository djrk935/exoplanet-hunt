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
