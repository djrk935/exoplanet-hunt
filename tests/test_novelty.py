"""Novelty labels on hand-built catalogs and candidates; no network."""
import math

import pandas as pd
import pytest

from exoplanets import novelty
from exoplanets.catalogs import KNOWN_COLS
from exoplanets.novelty import label, read_labels, write_labels
from exoplanets.search import Candidate, Event

TIC = 100
OFF = 2457000.0
NAN = float("nan")


def known(*rows):
    return pd.DataFrame([dict(tic=TIC, source="toi", name="x", period_d=NAN, epoch_bjd=NAN,
                              duration_h=3.0, depth_ppm=1000.0, disposition="PC") | r for r in rows],
                        columns=KNOWN_COLS)


def tces(*rows):
    return pd.DataFrame([dict(tic=TIC, period_d=NAN, epoch_bjd=NAN, duration_h=3.0, source_file="f") | r
                         for r in rows], columns=["tic", "period_d", "epoch_bjd", "duration_h", "source_file"])


def ev(t0, dur=0.125):
    return Event(TIC, t0, dur, 0.001, 9.0, 9.0, 1.0, 1, 50, 5.0, 5.0)


def cand(kind, events, period=None, dur=0.125):
    return Candidate("c1", TIC, kind, events, period, [], events[0].t0, dur, 0.001, 9.0, None)


EMPTY_K, EMPTY_T = known()[:0], tces()[:0]
PL = dict(period_d=10.0, epoch_bjd=OFF + 1500.0)  # a 10-d planet, transit at BTJD 1500


def test_periodic_match_harmonic():
    c = cand("periodic", [ev(1500.0), ev(1520.0), ev(1540.0)], period=20.0)
    lab, m = label(c, known(PL | dict(source="archive", disposition="confirmed")), EMPTY_T)
    assert lab == "KNOWN-PLANET" and m[0]["m"] == [2, 2, 2] and m[0]["events"] == [0, 1, 2]


def test_harmonic_matches_on_any_catalog_cycle():
    # a 2P or 3P candidate's transits are a subset of the row's, starting on any of its cycles (C1)
    k = known(PL | dict(source="archive", disposition="confirmed"))
    for period, start in ((20.0, 1510.0), (30.0, 1510.0), (30.0, 1520.0)):
        c = cand("periodic", [ev(start + j * period) for j in range(3)], period=period)
        lab, m = label(c, k, EMPTY_T)
        assert lab == "KNOWN-PLANET" and m[0]["m"] == [period / 10] * 3, (period, start)


ERR = dict(period_err_d=0.001, epoch_err_d=0.002)  # sigma_t(n = 50) = hypot(0.002, 0.05) = 0.05 d


def test_catalog_timing_errors_widen_tol_on_the_step_p_grid():
    # events 0.12 d after cycles 50-52: beyond tol (1.5 h = 0.0625 d), within tol + 3 sigma_t (about 0.21 d)
    times = [2000.12, 2010.12, 2020.12]
    per = cand("periodic", [ev(t) for t in times], period=10.0)
    assert label(per, known(PL | ERR), EMPTY_T)[0] == "KNOWN-CANDIDATE"
    assert label(cand("mono", [ev(2000.12)]), known(PL | ERR), EMPTY_T)[0] == "KNOWN-CANDIDATE"
    assert label(per, known(PL), EMPTY_T)[0] == "NEW"  # a missing sigma widens nothing
    assert label(per, known(PL | dict(period_err_d=0.001)), EMPTY_T)[0] == "KNOWN-CANDIDATE"
    half = cand("periodic", [ev(2000.12 + 5 * j) for j in range(3)], period=5.0)  # the P/2 grid widens too
    lab, rows = label(half, known(PL | ERR), EMPTY_T)
    assert lab == "KNOWN-CANDIDATE" and rows[0]["m"] == [0.5] * 3
    assert label(half, known(PL), EMPTY_T)[0] == "NEW"


def test_ephemeris_too_uncertain_is_shown_not_matched():
    # sigma_P = 0.01 d: at cycle 50, 3 sigma_t = 1.5 d passes 0.02 P = 0.2 d, so no event off the plain tol is matched
    k = known(PL | dict(period_err_d=0.01, epoch_err_d=0.002))
    for t in (2000.9, 2001.3):  # inside the capped tol (unresolved), and outside it but inside tol + 3 sigma_t
        lab, rows = label(cand("mono", [ev(t)]), k, EMPTY_T)
        assert lab == "NEW" and rows[0]["events"] == [] and rows[0]["too_uncertain"] is True, t
    assert label(cand("mono", [ev(2000.9)]), k, EMPTY_T)[1][0]["unresolved"] == [0]
    lab, rows = label(cand("mono", [ev(2000.02)]), k, EMPTY_T)  # inside the plain tol: still a match
    assert lab == "KNOWN-CANDIDATE" and rows[0]["unresolved"] == []
    assert label(cand("mono", [ev(2003.0)]), k, EMPTY_T)[1][0]["too_uncertain"] is False  # beyond 3 sigma_t too


def test_a_loose_ephemeris_rarely_makes_a_random_mono_known():
    # review finding: with the 0.1 P cap counted as a match, 23% of random events on a loose 10-d TOI were known
    import random
    rng = random.Random(1)
    k = known(PL | dict(period_err_d=0.01, epoch_err_d=0.002))
    n = sum(label(cand("mono", [ev(2000.0 + rng.uniform(0, 10))]), k, EMPTY_T)[0] != "NEW" for _ in range(2000))
    assert n / 2000 < 0.08


def test_a_drifted_known_planet_found_as_periodic_stays_known():
    # review finding: sigma_P = 5e-4, true P 1.6 sigma long, cycles 140-142: 3 sigma_t = 0.21 d passes 0.02 P, but a
    # period matched within 1% makes a chance phase match unlikely, so the widened fit counts
    k = known(PL | dict(period_err_d=5e-4, epoch_err_d=0.002))
    for cycles in ((140, 141, 142), (5, 6, 140)):
        times = [1500.0 + n * 10.0008 for n in cycles]
        c = cand("periodic", [ev(t) for t in times], period=10.0008)
        lab, rows = label(c, k, EMPTY_T)
        assert lab == "KNOWN-CANDIDATE" and rows[0]["unresolved"] == [], cycles
    lab, rows = label(cand("mono", [ev(1500.0 + 140 * 10.0008)]), k, EMPTY_T)  # the same event alone: unresolved
    assert lab == "NEW" and rows[0]["unresolved"] == [0]


def test_a_resolved_fit_at_another_multiplier_beats_an_unresolved_one():
    # sigma_P = 0.003 d at cycle 50: 3 sigma_t = 0.45 d, unresolved at m = 1; an event on the P/2 point is exact
    k = known(PL | dict(period_err_d=0.003, epoch_err_d=0.002))
    lab, rows = label(cand("mono", [ev(2005.0)]), k, EMPTY_T)
    assert lab == "KNOWN-CANDIDATE" and rows[0]["m"] == [0.5]


def test_duration_gate_waived_only_at_m1_when_every_event_aligns():
    k = known(PL | dict(duration_h=10.0))  # D_cand / D_row = 3 / 10 fails the gate
    on = cand("periodic", [ev(1500.0 + 10 * j) for j in range(3)], period=10.0)
    assert label(on, k, EMPTY_T)[0] == "KNOWN-CANDIDATE"
    off = cand("periodic", [ev(1500.0), ev(1510.0), ev(1520.3)], period=10.0)
    assert label(off, k, EMPTY_T)[0] == "NEW"
    assert label(cand("periodic", [ev(1500.0 + 20 * j) for j in range(3)], period=20.0), k, EMPTY_T)[0] == "NEW"
    assert label(cand("mono", [ev(1500.0)]), k, EMPTY_T)[0] == "NEW"


def test_periodic_from_transits_of_two_known_planets_is_known():
    # each event is a transit of one of two planets, at a period neither has (R62: per-event coverage at m = 1)
    k = known(PL | dict(source="archive", disposition="confirmed"),
              dict(period_d=7.0, epoch_bjd=OFF + 1504.0, source="archive", disposition="confirmed"))
    c = cand("periodic", [ev(1510.0), ev(1525.0), ev(1530.0)], period=13.0)
    lab, rows = label(c, k, EMPTY_T)
    assert lab == "KNOWN-PLANET" and [r["events"] for r in rows] == [[0, 2], [1]]
    assert [r["m"] for r in rows] == [[1, 1], [1]]
    lab, rows = label(cand("periodic", [ev(1510.0), ev(1525.0), ev(1535.5)], period=12.75), k, EMPTY_T)
    assert lab == "NEW" and [r["events"] for r in rows] == [[0], [1]]
    on_half = cand("periodic", [ev(1505.0), ev(1525.0), ev(1530.0)], period=12.5)  # 1505 is on PL's P/2 grid only
    assert label(on_half, k, EMPTY_T)[0] == "NEW"


def test_rows_list_every_same_star_row_with_offsets():
    k = known(PL | ERR | dict(name="TOI-1.01"), PL | dict(tic=7, name="other star"),
              dict(period_d=NAN, epoch_bjd=OFF + 1490.0, name="single"))
    t = tces(dict(period_d=10.0, epoch_bjd=OFF + 1500.0))
    lab, rows = label(cand("mono", [ev(2001.7)]), k, t)
    assert lab == "NEW" and [(r["kind"], r.get("name")) for r in rows] == [
        ("known", "TOI-1.01"), ("known", "single"), ("tce", None)]
    toi, single, tce = rows
    assert toi["events"] == [] and toi["offset_h"] == pytest.approx(1.7 * 24)
    assert toi["offset_sigma"] == pytest.approx(1.7 / math.hypot(0.002, 50 * 0.001))  # cycle 50
    assert single["offset_h"] == pytest.approx(511.7 * 24) and single["offset_sigma"] is None
    assert tce["offset_h"] == pytest.approx(1.7 * 24) and tce["offset_sigma"] is None
    per = cand("periodic", [ev(2000.0), ev(2010.3), ev(2019.9)], period=9.95)  # largest offset over the events
    assert label(per, k, t)[1][0]["offset_h"] == pytest.approx(0.3 * 24)


def test_mono_or_duo_overlapping_a_predicted_transit_is_flagged_not_known():
    # R62c: a 0.4-d box around a 3-h planet's predicted transit fails the duration gate; the row says it overlaps
    lab, rows = label(cand("mono", [ev(1510.1, 0.4)]), known(PL), EMPTY_T)
    assert lab == "NEW" and rows[0]["events"] == [] and rows[0]["overlaps"] == [0]
    duo = cand("duo", [ev(1520.0), ev(1540.1, 0.4)], period=20.1)
    lab, rows = label(duo, known(PL | dict(disposition="CP")), EMPTY_T)
    assert lab == "NEW" and rows[0]["events"] == [0] and rows[0]["overlaps"] == [1]
    assert label(cand("mono", [ev(1510.3, 0.4)]), known(PL), EMPTY_T)[1][0]["overlaps"] == []  # boxes apart
    assert label(cand("mono", [ev(1510.1, 0.4)]), EMPTY_K, tces(PL))[1][0]["overlaps"] == []  # known rows only


def test_each_matched_event_keeps_its_multiplier():
    lab, rows = label(cand("duo", [ev(1520.0), ev(1525.0)], period=5.0), known(PL), EMPTY_T)
    assert lab == "KNOWN-CANDIDATE" and rows[0]["events"] == [0, 1] and rows[0]["m"] == [1, 1 / 2]


def test_period_zero_toi_matched_by_epoch():
    k = known(dict(period_d=NAN, epoch_bjd=OFF + 1500.04))
    assert label(cand("mono", [ev(1500.0)]), k, EMPTY_T)[0] == "KNOWN-CANDIDATE"
    assert label(cand("mono", [ev(1500.2)]), k, EMPTY_T)[0] == "NEW"


def test_fp_label():
    assert label(cand("mono", [ev(1500.0)]), known(PL | dict(disposition="FP")), EMPTY_T)[0] == "KNOWN-EB/FP"


def test_tce_only():
    lab, m = label(cand("mono", [ev(1510.0)]), known(PL | dict(tic=7)), tces(PL))
    assert lab == "NEW-BUT-TCE-EXISTS" and m[0]["kind"] == "tce" and m[0]["label"] == "TCE"


def test_new():
    lab, rows = label(cand("mono", [ev(1501.7)]), known(PL), EMPTY_T)
    assert lab == "NEW" and len(rows) == 1 and rows[0]["events"] == [] and rows[0]["m"] == []
    assert label(cand("mono", [ev(1501.7)]), EMPTY_K, EMPTY_T) == ("NEW", [])


def test_btjd_vs_bjd():
    k = known(dict(period_d=NAN, epoch_bjd=OFF + 1500.04))  # period-less: no harmonic grid can alias
    assert label(cand("mono", [ev(1500.0)]), k, EMPTY_T)[0] == "KNOWN-CANDIDATE"
    assert label(cand("mono", [ev(1500.0 + OFF)]), k, EMPTY_T)[0] == "NEW"


def test_duo_across_two_known_planets_is_known():
    k = known(PL | dict(source="archive", disposition="confirmed"),
              dict(period_d=7.0, epoch_bjd=OFF + 1503.0, source="archive", disposition="confirmed"))
    lab, m = label(cand("duo", [ev(1520.0), ev(1524.0)], period=4.0), k, EMPTY_T)
    assert lab == "KNOWN-PLANET" and [d["events"] for d in m] == [[0], [1]]


def test_duo_with_one_unmatched_event_is_new():
    lab, m = label(cand("duo", [ev(1520.0), ev(1531.7)], period=11.7),
                   known(PL | dict(disposition="CP")), EMPTY_T)
    assert lab == "NEW" and len(m) == 1 and m[0]["events"] == [0] and m[0]["label"] == "KNOWN-PLANET"


def test_mixed_known_and_tce_events():
    c = cand("duo", [ev(1520.0), ev(1531.7)], period=11.7)
    t = tces(dict(period_d=NAN, epoch_bjd=OFF + 1531.7))
    assert label(c, known(PL), t)[0] == "NEW-BUT-TCE-EXISTS"


def test_duration_gate_blocks_chance_match():
    k = known(dict(period_d=1.0, epoch_bjd=OFF + 1500.0, duration_h=1.5, source="archive"))
    t = 1500.0 + 1 / 3  # on the m = 1/3 grid only
    assert label(cand("mono", [ev(t, 0.4)]), k, EMPTY_T)[0] == "NEW"
    assert label(cand("mono", [ev(t, 1.5 / 24)]), k, EMPTY_T)[0] == "KNOWN-PLANET"


def test_precedence():
    c = cand("mono", [ev(1500.0)])
    rows = lambda *d: known(*[PL | dict(disposition=x) for x in d])  # noqa: E731
    assert label(c, rows("CP", "FP", "PC"), EMPTY_T)[0] == "KNOWN-PLANET"
    assert label(c, rows("FP", "PC"), EMPTY_T)[0] == "KNOWN-EB/FP"


def test_r13_dispositions():
    c = cand("mono", [ev(1500.0)])
    ct = lambda d: known(PL | dict(source="ctoi", disposition=d))  # noqa: E731
    assert label(c, ct("FP"), EMPTY_T)[0] == "KNOWN-EB/FP"
    assert label(c, ct("PC"), EMPTY_T)[0] == "KNOWN-CANDIDATE"
    assert label(c, known(PL | dict(disposition="")), EMPTY_T)[0] == "KNOWN-CANDIDATE"


def test_write_read_labels_round_trip(tmp_path):
    _, m = label(cand("mono", [ev(1500.0)]), known(PL), EMPTY_T)
    write_labels(tmp_path, {"b": ("KNOWN-CANDIDATE", m), "a": ("NEW", [])})
    back = read_labels(tmp_path)
    assert list(back) == ["b", "a"] and back["a"] == ("NEW", [])
    assert back["b"][1][0]["depth_ppm"] == 1000.0 and back["b"][1][0]["events"] == [0]
    assert [p.name for p in tmp_path.iterdir()] == ["novelty.jsonl"]


def test_write_labels_syncs_before_the_rename(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(novelty.os, "fsync", lambda fd: synced.append(fd))
    write_labels(tmp_path, {"a": ("NEW", [])})
    assert len(synced) == 1 and read_labels(tmp_path) == {"a": ("NEW", [])}
    monkeypatch.setattr(novelty.json, "dumps", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        write_labels(tmp_path, {"b": ("NEW", [])})
    assert [p.name for p in tmp_path.iterdir()] == ["novelty.jsonl"]  # no stale .part


def test_nan_fields_read_back_as_none(tmp_path):
    k = known(dict(period_d=NAN, epoch_bjd=OFF + 1500.0, depth_ppm=NAN))
    _, m = label(cand("mono", [ev(1500.0)]), k, EMPTY_T)
    write_labels(tmp_path, {"a": ("KNOWN-CANDIDATE", m)})
    row = read_labels(tmp_path)["a"][1][0]
    assert row["period_d"] is None and row["depth_ppm"] is None
