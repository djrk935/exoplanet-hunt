from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exoplanets import config, manifest
from exoplanets.manifest import parse_curl_script, star_table

FIXTURE = Path(__file__).parent / "fixtures" / "tesscurl_sector_1_lc.sh"


def test_parse_curl():
    df = parse_curl_script(FIXTURE.read_text())
    assert df.tic.dtype == np.int64 and df.sector.dtype == np.int16
    assert set(df.sector) == {1} and len(df) == 5  # filename appears twice per line: one row each
    assert df.filename.is_unique and df.filename.str.endswith("-0120-s_lc.fits").all()
    assert 278660115 in set(df.tic)


def test_star_table_sorted_by_sector_count():
    files = pd.DataFrame({"tic": np.array([1, 2, 2, 2], dtype=np.int64),
                          "sector": np.array([5, 1, 2, 68], dtype=np.int16),
                          "filename": list("abcd")})
    t = star_table(files)
    assert list(t.tic) == [2, 1] and list(t.n_sectors) == [3, 1]
    assert list(t.sectors[0]) == [1, 2, 68]


def test_build_manifest_cached_and_skips_404(tmp_data, monkeypatch):
    calls = []

    def fake_download(url, dest):
        calls.append(url)
        if url.endswith("_2_lc.sh"):
            raise manifest.HTTPError(url, 404, "nf", None, None)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(FIXTURE.read_text())

    monkeypatch.setattr(manifest, "download_file", fake_download)
    with pytest.warns(UserWarning, match="sector 2"):
        df = manifest.build_manifest([1, 2])
    assert len(df) == 5 and set(df.sector) == {1}
    assert len(pd.read_parquet(tmp_data / "manifest" / "files.parquet")) == 5
    assert (tmp_data / "manifest" / "scripts" / "tesscurl_sector_1_lc.sh").exists()
    calls.clear()
    manifest.build_manifest([1])
    assert calls == []  # cached script not re-downloaded


@pytest.mark.network
def test_build_manifest_live(tmp_data):
    df = manifest.build_manifest([1, 2])
    assert set(df.sector) == {1, 2} and len(df) > 10000
    assert (tmp_data / "manifest" / "files.parquet").exists()


def test_build_manifest_of_no_sector_writes_an_empty_table_atomically(tmp_data, monkeypatch):
    assert manifest.build_manifest([]).empty  # no manifest folder yet
    path = tmp_data / "manifest" / "files.parquet"
    assert pd.read_parquet(path).empty
    real = pd.DataFrame.to_parquet

    def interrupted(self, dest, *a, **k):
        Path(dest).write_bytes(b"half a parquet file")
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(KeyboardInterrupt):
        manifest.build_manifest([])
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real)
    assert pd.read_parquet(path).empty
