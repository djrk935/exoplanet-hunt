import json

import numpy as np
import pytest
import wotan

import exoplanets.prepare as prepare
from exoplanets.prepare import build_star, load_star, prepare_star, read_sector
from synth import box, make_time, noisy_flux, write_sector_fits


def sector_file(tmp_path, sector, start, name=None, **kw):
    t = make_time(start)
    flux = kw.pop("flux", None)
    flux = noisy_flux(t, seed=sector) if flux is None else flux
    return write_sector_fits(tmp_path / (name or f"s{sector}.fits"), sector, t, flux, **kw), t


def test_read_sector_native_float(tmp_path):
    p, t = sector_file(tmp_path, 5, 1400.0, crowdsap=0.9, flfrcsap=0.8)
    s = read_sector(p)
    assert s.sector == 5 and s.crowdsap == pytest.approx(0.9) and s.flfrcsap == pytest.approx(0.8)
    assert s.time.dtype == np.float64 and s.time.dtype.isnative and s.pdcsap.dtype.isnative
    assert s.quality.dtype == np.int32
    np.testing.assert_allclose(s.time, t)


def test_scattered_light_excluded_from_search(tmp_path):
    t = make_time(1400.0)
    q = np.zeros(t.size, np.int32)
    q[100:200] = 4096
    q[300] = 32
    flux = noisy_flux(t)
    flux[100:150] = np.nan  # as in recent sectors; 150:200 keep finite PDCSAP so only the quality mask can reject them
    p = write_sector_fits(tmp_path / "a.fits", 1, t, flux, quality=q)
    star = build_star(1, [read_sector(p)])
    assert (star.quality & 4096 != 0).sum() == 100
    assert not star.good[star.quality & 4096 != 0].any()
    assert not star.good[300]
    assert not star.good[150:200].any()
    for w in star.flat:
        assert np.isnan(star.flat[w][150:200]).all()
    assert np.isnan(star.flat[1.0][~star.good]).all()
    assert star.good.sum() == t.size - 101


def test_sorted_unique_time(tmp_path):
    p1, _ = sector_file(tmp_path, 1, 1400.0)
    p2, _ = sector_file(tmp_path, 2, 1420.0)  # overlaps sector 1 (27 d long)
    sectors = [read_sector(p2), read_sector(p1)]  # out of order on purpose
    sectors[0].time[10] = np.nan  # non-finite time is dropped entirely
    star = build_star(1, sectors)
    assert np.all(np.diff(star.time) > 0)
    assert np.isfinite(star.time).all()
    for a in (star.flux, star.quality, star.sector, star.good, star.flat[0.5], star.flat_err[0.5]):
        assert a.shape == star.time.shape


def test_duplicate_time_keeps_first(tmp_path):
    p1, _ = sector_file(tmp_path, 1, 1400.0)
    p2, _ = sector_file(tmp_path, 2, 1400.0)
    star = build_star(1, [read_sector(p1), read_sector(p2)])
    assert np.all(np.diff(star.time) > 0)
    assert set(np.unique(star.sector)) == {1}


def test_all_nan_sector_skipped(tmp_data):
    p1, _ = sector_file(tmp_data / "raw", 1, 1400.0)
    t = make_time(1430.0)
    p2 = write_sector_fits(tmp_data / "raw" / "s2.fits", 2, t, np.full(t.size, np.nan))
    out = prepare_star(7, [p1, p2])
    assert out == tmp_data / "derived" / "lc" / "7.npz"
    star = load_star(7)
    assert star.meta["skipped_sectors"] == [2]
    assert star.meta["sectors"] == [1]
    assert set(np.unique(star.sector)) == {1}


def test_every_sector_skipped_raises(tmp_path):
    t = make_time(1400.0)
    p = write_sector_fits(tmp_path / "a.fits", 3, t, np.full(t.size, np.nan))
    with pytest.raises(ValueError, match="S3: no good cadence"):
        build_star(1, [read_sector(p)])


def test_negative_flux_sector_skipped_with_reason(tmp_data):
    # C3: dividing by a negative median would turn every dip into a bump; the sector is skipped and the reason kept
    p1, _ = sector_file(tmp_data / "raw", 1, 1400.0)
    t = make_time(1430.0)
    p2 = write_sector_fits(tmp_data / "raw" / "s2.fits", 2, t, -noisy_flux(t, seed=2))
    t3 = make_time(1460.0)
    p3 = write_sector_fits(tmp_data / "raw" / "s3.fits", 3, t3, np.full(t3.size, np.nan))
    prepare_star(7, [p1, p2, p3])
    star = load_star(7)
    assert star.meta["sectors"] == [1] and star.meta["skipped_sectors"] == [2, 3]
    assert star.meta["skip_reasons"] == {2: "median good PDCSAP <= 0", 3: "no good cadence"}
    assert set(np.unique(star.sector)) == {1}


def test_star_prepared_before_skip_reasons_loads(tmp_data):
    p1, _ = sector_file(tmp_data / "raw", 1, 1400.0)
    out = prepare_star(7, [p1])
    with np.load(out) as z:
        a = {k: z[k] for k in z.files}
    meta = json.loads(str(a.pop("meta")))
    del meta["skip_reasons"]
    with open(out, "wb") as f:
        np.savez_compressed(f, meta=json.dumps(meta), **a)
    assert load_star(7).meta["skip_reasons"] == {}


def test_bad_flux_error_is_not_good(tmp_path):
    t = make_time(1400.0)
    err = np.full(t.size, 1.5)
    err[10:20], err[20:30], err[30:40] = 0.0, -1.0, np.nan
    star = build_star(1, [read_sector(write_sector_fits(tmp_path / "a.fits", 1, t, noisy_flux(t), pdcsap_err=err))])
    assert not star.good[10:40].any() and star.good[40:100].all()
    assert np.isnan(star.flat[1.0][10:40]).all()


def test_roundtrip_dtypes_and_meta(tmp_data):
    p1, _ = sector_file(tmp_data / "raw", 1, 1400.0, crowdsap=0.9, flfrcsap=0.95)
    p2, _ = sector_file(tmp_data / "raw", 2, 1430.0, flux=noisy_flux(make_time(1430.0), level=8000.0, seed=2))
    prepare_star(9, [p1, p2])
    assert not list((tmp_data / "derived" / "lc").glob("*.part*"))
    s = load_star(9)
    assert s.tic == 9
    assert s.time.dtype == np.float64 and s.flux.dtype == np.float64 and s.flat[0.5].dtype == np.float64
    assert s.good.dtype == bool and s.quality.dtype == np.int32 and s.sector.dtype == np.int16
    assert set(s.flat) == set(s.flat_err) == {0.5, 1.0, 2.5, 3.5}
    # per-sector normalisation: both sectors sit at 1 despite different levels
    for sec in (1, 2):
        assert np.median(s.flux[s.good & (s.sector == sec)]) == pytest.approx(1.0, abs=1e-4)
    # sap is stored raw
    assert np.nanmedian(s.sap[s.sector == 2]) > 5000
    assert s.meta["crowdsap"] == {1: 0.9, 2: 1.0}


def test_flat_err_scaled_by_trend(tmp_path):
    p, _ = sector_file(tmp_path, 1, 1400.0)
    star = build_star(1, [read_sector(p)])
    g = star.good
    np.testing.assert_allclose(star.flat_err[1.0][g] / star.flux_err[g], 1 / (star.flux[g] / star.flat[1.0][g]), rtol=1e-9)
    assert np.isnan(star.flat_err[1.0][~g]).all()


# High-SNR guard: covers the regime where the dip is many noise-widths deep.
def test_long_transit_survives_widest_window(tmp_path):
    t = make_time(1400.0)
    t0, dur, depth = 1405.0, 1.0, 1000e-6  # 24 h, 1000 ppm
    in_tr = np.abs(t - t0) <= dur / 2
    p = write_sector_fits(tmp_path / "a.fits", 1, t, noisy_flux(t, rel_noise=1e-4) * box(t, t0, dur, depth))  # 100 ppm per cadence; see report for noise dependence
    star = build_star(1, [read_sector(p)])
    f = star.flat[3.5]
    mask = np.isin(star.time, t[in_tr]) & star.good
    assert mask.sum() > 700
    assert 1 - np.nanmedian(f[mask]) > 0.8 * depth


def test_long_transit_retention_at_typical_noise(tmp_path):
    """Same 24 h, 1000 ppm box at w=3.5 with 300 ppm white noise: biweight only partly rejects the dip.

    Measured retention is about 0.77-0.83 here; the no-rejection limit is 1 - T/w = 1 - 1/3.5 = 0.714.
    Vetting re-measures depth with the transit masked, so this loss only affects search sensitivity.
    """
    t = make_time(1400.0)
    t0, dur, depth = 1405.0, 1.0, 1000e-6
    p = write_sector_fits(tmp_path / "a.fits", 1, t, noisy_flux(t, rel_noise=3e-4, seed=1) * box(t, t0, dur, depth))
    star = build_star(1, [read_sector(p)])
    mask = (np.abs(star.time - t0) <= dur / 2) & star.good
    assert (1 - np.nanmedian(star.flat[3.5][mask])) / depth >= 0.70


@pytest.mark.network
def test_real_spoc_file(tmp_data):
    from exoplanets.fetch import download, s3_url

    name = "tess2018206045859-s0001-0000000150428135-0120-s_lc.fits"
    (path,) = download([s3_url(150428135, 1, name)])
    s = read_sector(path)
    assert s.sector == 1
    assert 0 < s.crowdsap <= 1 and 0 < s.flfrcsap <= 1
    assert s.time.dtype == np.float64
    star = build_star(150428135, [s])
    assert np.all(np.diff(star.time) > 0)
    assert star.good.mean() > 0.5
    for w, f in star.flat.items():
        assert np.isfinite(f[star.good]).all()
        assert abs(np.median(f[star.good]) - 1) < 1e-3


def test_window_length_passed(tmp_path, monkeypatch):
    calls = []
    real = wotan.flatten

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(prepare.wotan, "flatten", spy)
    p, _ = sector_file(tmp_path, 1, 1400.0)
    build_star(1, [read_sector(p)])
    assert sorted(c["window_length"] for c in calls) == [0.5, 1.0, 2.5, 3.5]
    for c in calls:
        assert c["method"] == "biweight"
        assert c["break_tolerance"] == c["window_length"] / 2
        assert c["edge_cutoff"] == 0
        assert c["return_trend"] is True
