"""Novelty labels on hand-built catalogs and candidates; no network."""

import pandas as pd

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
    assert lab == "KNOWN-PLANET" and m[0]["m"] == 2 and m[0]["events"] == [0, 1, 2]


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
    assert label(cand("mono", [ev(1501.7)]), known(PL), EMPTY_T) == ("NEW", [])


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


def test_nan_fields_read_back_as_none(tmp_path):
    k = known(dict(period_d=NAN, epoch_bjd=OFF + 1500.0, depth_ppm=NAN))
    _, m = label(cand("mono", [ev(1500.0)]), k, EMPTY_T)
    write_labels(tmp_path, {"a": ("KNOWN-CANDIDATE", m)})
    row = read_labels(tmp_path)["a"][1][0]
    assert row["period_d"] is None and row["depth_ppm"] is None
