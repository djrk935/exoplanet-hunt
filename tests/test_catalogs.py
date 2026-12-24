import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.table import MaskedColumn, Table

from exoplanets import catalogs

FIX = Path(__file__).parent / "fixtures"
DAY = "2026-01-01"


@pytest.fixture
def known(tmp_data):
    d = tmp_data / "catalogs" / DAY
    d.mkdir(parents=True)
    for n, f in [("toi", "toi_small"), ("ctoi", "ctoi_small"), ("pscomppars", "pscomppars_small")]:
        shutil.copy(FIX / f"{f}.csv", d / f"{n}.csv")
    return catalogs.load_known(DAY)


def test_period_zero_becomes_nan(known):
    assert known.loc[known.name == "TOI-SINGLE", "period_d"].isna().all()


def test_ctoi_blank_and_zero_period_become_nan(known):
    c = known.query("source=='ctoi'")
    assert c.period_d.isna().sum() == 2 and c.period_d.notna().sum() == 4


def test_tic_int64(known):
    assert known.tic.dtype == np.int64
    assert 207778235 in set(known.tic)


def test_columns_and_sources(known):
    assert list(known.columns) == ["tic", "source", "name", "period_d", "epoch_bjd", "duration_h", "depth_ppm",
                                   "disposition", "period_err_d", "epoch_err_d"]
    assert set(known.source) == {"toi", "ctoi", "archive"}


def test_timing_errors_carried(known):
    row = lambda name: known.loc[known.name == name].iloc[0]  # noqa: E731
    assert (row("WASP-46 b").epoch_err_d, row("WASP-46 b").period_err_d) == (0.00026, 2.1e-07)
    assert (row("17361.01").epoch_err_d, row("17361.01").period_err_d) == (0.0021, 0.00012)
    assert (row("Kepler-1711 b").epoch_err_d, row("Kepler-1711 b").period_err_d) == (0.0015, 0.0004)
    assert np.isnan(row("TOI-SINGLE").epoch_err_d) and np.isnan(row("TOI-SINGLE").period_err_d)


def test_archive_query_asks_for_timing_errors():
    assert "pl_orbpererr1" in catalogs.URLS["pscomppars"] and "pl_tranmiderr1" in catalogs.URLS["pscomppars"]


def test_archive_snapshot_without_timing_errors_loads(tmp_path):
    # snapshots fetched before the archive query asked for the errors have no such columns: the errors are NaN
    d = tmp_path / "catalogs" / DAY
    d.mkdir(parents=True)
    shutil.copy(FIX / "toi_small.csv", d / "toi.csv")
    shutil.copy(FIX / "ctoi_small.csv", d / "ctoi.csv")
    pd.read_csv(FIX / "pscomppars_small.csv").drop(columns=["pl_orbpererr1", "pl_tranmiderr1"]).to_csv(
        d / "pscomppars.csv", index=False)
    arc = catalogs.load_known(DAY, root=tmp_path).query("source == 'archive'")
    assert len(arc) == 3 and arc[["period_err_d", "epoch_err_d"]].isna().all().all()


def test_archive_depth_percent_to_ppm(known):
    assert known.loc[known.name == "Kepler-1711 b", "depth_ppm"].item() == pytest.approx(301.2)


def test_dispositions_kept(known):
    assert set(known.query("source=='toi'").disposition) >= {"CP", "KP", "PC", "FP", "FA"}


def test_ctoi_disposition_falls_back_to_user(known):
    assert known.loc[known.name == "17361.01", "disposition"].item() == "PC"


def test_load_known_explicit_root(tmp_path):
    d = tmp_path / "catalogs" / DAY
    d.mkdir(parents=True)
    shutil.copy(FIX / "toi_small.csv", d / "toi.csv")
    shutil.copy(FIX / "ctoi_small.csv", d / "ctoi.csv")
    shutil.copy(FIX / "pscomppars_small.csv", d / "pscomppars.csv")
    assert len(catalogs.load_known(DAY, root=tmp_path)) == 8 + 6 + 3


def test_fetch_catalogs_skips_existing(tmp_data, monkeypatch):
    d = tmp_data / "catalogs" / DAY
    d.mkdir(parents=True)
    (d / "toi.csv").write_text("keep")
    calls = []
    monkeypatch.setattr(catalogs, "_download", lambda url, dest: (calls.append(url), dest.write_text("x")))
    assert catalogs.fetch_catalogs(DAY) == d
    assert len(calls) == 2 and (d / "toi.csv").read_text() == "keep"


def _tic_table(rad):
    return Table({
        "ID": ["1", "2"],
        "rad": MaskedColumn([rad, 1.5], mask=[rad is None, False]),
        "mass": [0.9, 1.1], "rho": [1.2, 0.8], "Teff": [5600.0, 6000.0],
        "Tmag": [10.0, 11.0], "contratio": [0.0, 0.01],
        "lumclass": MaskedColumn(["DWARF", "DWARF"], mask=[False, False]),
    })


def test_missing_stellar_params_are_nan(tmp_data, monkeypatch):
    monkeypatch.setattr(catalogs.Catalogs, "query_criteria", lambda **kw: _tic_table(None))
    df = catalogs.fetch_tic_params([1, 2])
    assert list(df.columns) == ["tic", "rad", "mass", "rho", "teff", "tmag", "contratio", "lumclass"]
    assert df.tic.dtype == np.int64
    assert np.isnan(df.set_index("tic").loc[1, "rad"]) and df.set_index("tic").loc[2, "rad"] == 1.5


def test_tic_params_cached(tmp_data, monkeypatch):
    seen = []

    def q(**kw):
        seen.append(list(kw["ID"]))
        return _tic_table(1.0)

    monkeypatch.setattr(catalogs.Catalogs, "query_criteria", q)
    catalogs.fetch_tic_params([1, 2])
    df = catalogs.fetch_tic_params([2, 1])
    assert len(seen) == 1 and set(df.tic) == {1, 2}
    assert (tmp_data / "catalogs" / "tic_params.parquet").exists()


def test_fetch_tces_parses_bulk_csvs(tmp_data, monkeypatch):
    page = '<a href="/x/a_dvr-tcestats.csv">a</a><a href="/x/other.csv">o</a>'
    body = "#c\n#d\ntceid,ticid,tce_period,tce_time0bt,tce_duration,tce_depth\n1,594723,2.05,4319.2,2.85,17038.2\n"

    def dl(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page if url.endswith(".html") else body)

    monkeypatch.setattr(catalogs, "_download", dl)
    df = catalogs.fetch_tces(DAY)
    row = df.iloc[0]
    assert len(df) == 1 and row.tic == 594723 and row.epoch_bjd == pytest.approx(2461319.2)
    assert (row.period_d, row.duration_h, row.source_file) == (2.05, 2.85, "a_dvr-tcestats.csv")


def test_fetch_tces_raises_without_links(tmp_data, monkeypatch):
    def dl(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("<html>error</html>")

    monkeypatch.setattr(catalogs, "_download", dl)
    with pytest.raises(RuntimeError, match="tcestats"):
        catalogs.fetch_tces(DAY)
    assert not (tmp_data / "catalogs" / DAY / "tce" / "index.html").exists()


def test_fetch_tces_dedupes_links(tmp_data, monkeypatch):
    page = '<a href="/x/a_dvr-tcestats.csv">a</a><a href="/x/a_dvr-tcestats.csv">again</a>'
    body = "#c\ntceid,ticid,tce_period,tce_time0bt,tce_duration,tce_depth\n1,594723,2.05,4319.2,2.85,17038.2\n"
    fetched = []

    def dl(url, dest):
        fetched.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page if url.endswith(".html") else body)

    monkeypatch.setattr(catalogs, "_download", dl)
    assert len(catalogs.fetch_tces(DAY)) == 1
    assert sum(u.endswith("tcestats.csv") for u in fetched) == 1


def test_tic_params_large_request_is_chunked_and_fast(tmp_data, monkeypatch):
    n = 120_000
    seen = []

    def q(**kw):
        ids = list(kw["ID"])
        seen.append(len(ids))
        return Table({"ID": [str(i) for i in ids], "rad": [1.0] * len(ids), "mass": [1.0] * len(ids),
                      "rho": [1.0] * len(ids), "Teff": [5000.0] * len(ids), "Tmag": [10.0] * len(ids),
                      "contratio": [0.0] * len(ids), "lumclass": ["DWARF"] * len(ids)})

    monkeypatch.setattr(catalogs.Catalogs, "query_criteria", q)
    t0 = time.monotonic()
    df = catalogs.fetch_tic_params(list(range(1, n + 1)))
    assert len(df) == n and seen == [500] * 240
    assert time.monotonic() - t0 < 30
    seen.clear()
    assert len(catalogs.fetch_tic_params(list(range(1, n + 1)))) == n and seen == []  # cached, no O(n^2)


@pytest.mark.network
def test_live_catalog_sizes(tmp_data):
    today = date.today().isoformat()
    catalogs.fetch_catalogs(today)
    assert len(catalogs.load_known(today)) > 15000


def test_tic_params_keep_finished_batches_when_a_query_fails(tmp_data, monkeypatch):
    calls = []

    def q(**kw):
        calls.append(1)
        if len(calls) == 3:
            raise ConnectionError("MAST down")
        return Table({"ID": [str(i) for i in kw["ID"]], "rad": [1.0] * len(kw["ID"]), "mass": [1.0] * len(kw["ID"]),
                      "rho": [1.0] * len(kw["ID"]), "Teff": [5000.0] * len(kw["ID"]),
                      "Tmag": [10.0] * len(kw["ID"]), "contratio": [0.0] * len(kw["ID"]),
                      "lumclass": ["DWARF"] * len(kw["ID"])})

    monkeypatch.setattr(catalogs.Catalogs, "query_criteria", q)
    with pytest.raises(ConnectionError):
        catalogs.fetch_tic_params(list(range(1, 1501)))
    calls.clear()
    assert len(catalogs.fetch_tic_params(list(range(1, 1501)))) == 1500 and len(calls) == 1  # only batch 3 redone


def test_empty_mast_chunk_is_skipped(tmp_data, monkeypatch):
    monkeypatch.setattr(catalogs.Catalogs, "query_criteria", lambda **kw: Table())  # no row and no column
    df = catalogs.fetch_tic_params([1, 2])
    assert df.empty and list(df.columns) == catalogs.TIC_COLS


def test_tic_cache_write_is_atomic(tmp_data, monkeypatch):
    monkeypatch.setattr(catalogs.Catalogs, "query_criteria", lambda **kw: _tic_table(1.0))
    catalogs.fetch_tic_params([1, 2])
    real = pd.DataFrame.to_parquet

    def interrupted(self, dest, *a, **k):
        Path(dest).write_bytes(b"half a parquet file")
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(KeyboardInterrupt):
        catalogs.fetch_tic_params([3])
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real)
    assert set(catalogs.fetch_tic_params([1, 2]).tic) == {1, 2}  # the cache still reads
