"""Hunt: star selection, the durable run and the review filter. No network."""
import json
import types
import urllib.error

import numpy as np
import pandas as pd
import pytest

from exoplanets import blindtest, catalogs, config, fetch, hunt, manifest, search
from synth import noisy_flux
from test_blindtest import DAY, planet_flux, setup_run, write_manifest
from test_review import built, tmp_run  # noqa: F401  (fixtures)


def tmag_table(tmags):
    return lambda tics: pd.DataFrame({"tic": np.array(sorted(tics), dtype=np.int64),
                                      "tmag": [tmags[t] for t in sorted(tics)]}).reindex(columns=catalogs.TIC_COLS)


def test_select_cuts_draws_and_writes_targets(tmp_data, monkeypatch):
    monkeypatch.setattr(manifest, "build_manifest", lambda sectors: None)
    # stars 1-5 have 12 sectors, 6-8 have 3; star 4 is faint, star 5 has no Tmag
    write_manifest(tmp_data, {**{t: list(range(1, 13)) for t in range(1, 6)}, **{t: [1, 2, 3] for t in (6, 7, 8)}})
    asked = []
    tm = tmag_table({1: 9.0, 2: 10.0, 3: 13.0, 4: 13.5, 5: np.nan})
    monkeypatch.setattr(catalogs, "fetch_tic_params", lambda tics: asked.append(sorted(tics)) or tm(tics))
    out = hunt.select(min_sectors=10, max_tmag=13, limit=2, seed=1)
    assert asked == [[1, 2, 3, 4, 5]]  # TIC parameters only for stars that pass the sector cut
    t = pd.read_csv(tmp_data / "hunt" / "targets.csv", dtype={"sectors": str})
    assert list(t.columns) == ["tic", "sectors", "tmag", "n_sectors"]
    assert len(t) == 2 and set(t.tic) <= {1, 2, 3} and list(t.tic) == sorted(t.tic)
    assert (t.sectors == " ".join(map(str, range(1, 13)))).all() and (t.n_sectors == 12).all()
    assert out["n_stars"] == 2 and out["n_files"] == 24
    assert out["gb"] == pytest.approx(24 * 2.0e6 / 1e9)  # no FITS under raw: 2.0 MB per file
    assert hunt.select(min_sectors=10, max_tmag=13, limit=2, seed=1) == out  # seeded
    drawn = set()
    for seed in range(12):  # random, not most-sectors-first: other seeds draw other pairs
        hunt.select(10, 13, 2, seed=seed)
        drawn.add(tuple(pd.read_csv(tmp_data / "hunt" / "targets.csv").tic))
    assert len(drawn) > 1


def test_select_estimates_size_from_fits_on_disk(tmp_data, monkeypatch):
    monkeypatch.setattr(manifest, "build_manifest", lambda sectors: None)
    write_manifest(tmp_data, {1: list(range(1, 11))})
    monkeypatch.setattr(catalogs, "fetch_tic_params", tmag_table({1: 9.0}))
    raw = tmp_data / "raw" / "x"
    raw.mkdir(parents=True)
    (raw / "a.fits").write_bytes(b"0" * 1000)
    (raw / "b.fits").write_bytes(b"0" * 3000)
    (raw / "c.fits.part").write_bytes(b"0" * 99999)
    assert hunt.select(10, 13, 5, seed=1)["gb"] == pytest.approx(10 * 2000 / 1e9)


RUN_FILES = ["run.json", "stellar.jsonl", "candidates.jsonl", "checks.jsonl", "novelty.jsonl", "timing.csv"]
STARS = {111: planet_flux, 222: lambda t: noisy_flux(t, seed=3), 333: None}  # 333 is a corrupt file


def setup_hunt(tmp_data, monkeypatch, stars=STARS):
    setup_run(tmp_data, monkeypatch, stars)
    d = tmp_data / "hunt"
    d.mkdir()
    pd.DataFrame({"tic": list(stars), "sectors": ["1"] * len(stars), "tmag": 9.0, "n_sectors": 1}
                 ).to_csv(d / "targets.csv", index=False)


def outputs(run_dir):
    return {f: (run_dir / f).read_text() for f in RUN_FILES[1:] if f != "timing.csv"} | {
        "tics": list(pd.read_csv(run_dir / "timing.csv").tic)}


def test_run_downloads_in_batches_and_writes_the_run_files(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    batches = []
    monkeypatch.setattr(fetch, "download", lambda urls, *a, **k: batches.append(len(urls)))
    run_dir = hunt.run("h1", batch=2)
    assert batches == [2, 1] and run_dir == tmp_data / "runs" / "h1"
    for f in RUN_FILES:
        assert (run_dir / f).exists(), f
    assert not (run_dir / "inverted").exists()
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["set_name"] == "hunt" and meta["catalog_day"] == DAY and meta["invert"] is False
    assert meta["n_stars"] == 3
    err = [json.loads(x) for x in (run_dir / "errors.jsonl").read_text().splitlines()]
    assert [e["tic"] for e in err] == [333] and err[0]["stage"] == "prepare"
    assert list(pd.read_csv(run_dir / "timing.csv").tic) == [111, 222]
    assert [json.loads(x)["tic"] for x in (run_dir / "stellar.jsonl").read_text().splitlines()] == [111, 222, 333]
    assert any(c.tic == 111 for c in search.read_candidates(run_dir))


def test_interrupted_run_resumes_and_matches_a_clean_run(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    clean = outputs(hunt.run("clean", batch=1))
    real, calls = blindtest.process_star, []

    def flaky(tic, *a, **k):
        calls.append(tic)
        if tic == 222 and len(calls) == 2:
            raise KeyboardInterrupt
        return real(tic, *a, **k)

    monkeypatch.setattr(blindtest, "process_star", flaky)
    with pytest.raises(KeyboardInterrupt):
        hunt.run("h2", batch=1)
    run_dir = tmp_data / "runs" / "h2"
    assert outputs(run_dir)["tics"] == [111]  # the finished star is already in the run files
    (run_dir / "stars" / ".333.tmp").mkdir()  # debris of a crash during a commit
    calls.clear()
    hunt.run("h2", batch=1)
    assert calls == [222, 333]  # 111 is not run again
    assert outputs(run_dir) == clean
    calls.clear()
    hunt.run("h2", batch=1)
    assert calls == [333] and outputs(run_dir) == clean  # only the errored star is retried


def interrupt_first(monkeypatch, tic):
    """Make blindtest.process_star raise KeyboardInterrupt the first time it reaches star `tic`; returns the calls."""
    real, calls, fired = blindtest.process_star, [], []

    def flaky(t, *a, **k):
        calls.append(t)
        if t == tic and not fired:
            fired.append(t)
            raise KeyboardInterrupt
        return real(t, *a, **k)

    monkeypatch.setattr(blindtest, "process_star", flaky)
    return calls


def test_bare_run_resumes_the_newest_unfinished_hunt_run(tmp_data, monkeypatch, capsys):
    setup_hunt(tmp_data, monkeypatch)
    calls = interrupt_first(monkeypatch, 222)
    with pytest.raises(KeyboardInterrupt):
        hunt.run(batch=1)
    (run_dir,) = (tmp_data / "runs").iterdir()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"starting hunt run {run_dir}: 3 of 3 stars to do"  # printed before the first batch
    assert out[1].startswith("[1/3] TIC 111: 1 sectors, ") and out[1].endswith(" candidates") and len(out) == 2
    calls.clear()
    assert hunt.run(batch=1) == run_dir and calls == [222, 333]  # resumed: 111 is not run again
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"resuming hunt run {run_dir}: 2 of 3 stars to do"
    assert out[2].startswith("[2/2] TIC 333: 1 sectors, ") and " s, prepare failed: " in out[2]
    calls.clear()
    assert hunt.run(batch=1) == run_dir and calls == [333]  # an errored star is still to do
    new = hunt.run(batch=1, new=True)
    assert new != run_dir and calls == [333, 111, 222, 333]


def test_bare_run_picks_the_newest_unfinished_run_and_starts_one_when_all_are_finished(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)  # 333 is corrupt, so these runs stay unfinished
    for run_id, created in (("b", "2026-12-20T00:00:00+00:00"), ("a", "2026-12-21T00:00:00+00:00")):
        meta = hunt.run(run_id) / "run.json"
        meta.write_text(json.dumps(json.loads(meta.read_text()) | {"created_utc": created}))
    assert hunt.run() == tmp_data / "runs" / "a"
    (tmp_data / "hunt" / "targets.csv").write_text("tic,sectors,tmag,n_sectors\n111,1,9.0,1\n")
    done = hunt.run(new=True)
    assert done not in (tmp_data / "runs" / "a", tmp_data / "runs" / "b") and not (done / "errors.jsonl").exists()
    for run_id in ("a", "b"):
        (tmp_data / "runs" / run_id / "run.json").unlink()  # no longer hunt runs
    assert hunt.run() not in (done, tmp_data / "runs" / "a", tmp_data / "runs" / "b")  # done is finished


def test_resume_reads_the_targets_the_run_started_with(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    calls = interrupt_first(monkeypatch, 222)
    with pytest.raises(KeyboardInterrupt):
        hunt.run("t1", batch=1)
    (tmp_data / "hunt" / "targets.csv").write_text("tic,sectors,tmag,n_sectors\n111,1,9.0,1\n")  # a later select
    calls.clear()
    hunt.run("t1", batch=1)
    assert calls == [222, 333]


def test_run_stops_before_downloading_when_disk_space_is_short(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    downloads, calls = [], []
    monkeypatch.setattr(fetch, "download", lambda urls, *a, **k: downloads.append(urls))
    monkeypatch.setattr(blindtest, "process_star", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(hunt.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=1000))
    with pytest.raises(OSError, match=r"GB needed .* GB free"):
        hunt.run("s1")
    assert not downloads and not calls


def test_run_refuses_an_existing_run_that_is_not_a_hunt(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    (tmp_data / "runs" / "calib-1").mkdir(parents=True)
    (tmp_data / "runs" / "calib-1" / "run.json").write_text(json.dumps({"set_name": "calib"}))
    with pytest.raises(FileExistsError):
        hunt.run("calib-1")


def test_review_of_a_hunt_run_has_only_new_candidates_that_do_not_fail(tmp_run):
    from dataclasses import replace
    from exoplanets.checks import read_checks, write_checks
    from exoplanets.novelty import write_labels
    from exoplanets.review.build import build_review
    from test_review import TIC
    p, d, m = f"{TIC}-periodic", f"{TIC}-duo", f"{TIC}-mono"
    res = read_checks(tmp_run)
    res[m] = [replace(r, status="fail") for r in res[m]]  # a NEW candidate that fails
    write_checks(tmp_run, res)
    write_labels(tmp_run, {p: ("KNOWN-CANDIDATE", []), d: ("NEW-BUT-TCE-EXISTS", []), m: ("NEW", [])})
    meta = json.loads((tmp_run / "run.json").read_text())
    text = build_review(tmp_run).read_text()  # not a hunt run: everything is reviewed
    assert all(f'href="{c}.html"' in text for c in (p, d, m))
    (tmp_run / "run.json").write_text(json.dumps(meta | {"set_name": "hunt"}))
    text = build_review(tmp_run).read_text()
    assert f'href="{d}.html"' in text and p not in text and m not in text and "1 candidates" in text


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "msg", {}, None)


def only_tic_fails(bad, exc, count=None):
    """A fake fetch.download that raises exc for any URL of star `bad` (every time, or the first `count` times)."""
    seen = []

    def dl(urls, *a, **k):
        if any(f"tess{bad}-" in u for u in urls) and (count is None or len(seen) < count):
            seen.append(urls)
            raise exc
    return dl


def test_permanent_download_error_is_a_star_error_and_the_run_completes(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    monkeypatch.setattr(fetch, "download", only_tic_fails(222, http_error(404)))
    run_dir = hunt.run("d1", batch=3)
    err = [json.loads(x) for x in (run_dir / "errors.jsonl").read_text().splitlines()]
    assert {(e["tic"], e["stage"]) for e in err} == {(222, "download"), (333, "prepare")}
    assert list(pd.read_csv(run_dir / "timing.csv").tic) == [111]


def test_a_permanent_download_error_does_not_keep_a_run_unfinished(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch, stars={111: planet_flux, 222: STARS[222]})
    monkeypatch.setattr(fetch, "download", only_tic_fails(222, http_error(404)))
    old = hunt.run("d1", batch=2)
    assert hunt.run() != old  # a bare run starts afresh instead of resuming d1 for good
    calls = []
    monkeypatch.setattr(fetch, "download", lambda urls, *a, **k: calls.append(urls))
    hunt.run("d1")  # naming the run still retries the star
    assert calls and all("tess222-" in u for us in calls for u in us)


def test_transient_download_error_stops_the_run_and_a_rerun_finishes_it(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    clean = outputs(hunt.run("clean", batch=1))
    monkeypatch.setattr(fetch, "download", only_tic_fails(222, urllib.error.URLError("offline"), count=2))
    with pytest.raises(urllib.error.URLError):
        hunt.run("d2", batch=1)
    assert outputs(tmp_data / "runs" / "d2")["tics"] == [111]
    hunt.run("d2", batch=1)
    assert outputs(tmp_data / "runs" / "d2") == clean


def test_resume_retries_errored_stars_and_clears_errors(tmp_data, monkeypatch):
    setup_hunt(tmp_data, monkeypatch)
    run_dir = hunt.run("r1")
    assert (run_dir / "errors.jsonl").exists()  # 333 is a corrupt file
    t = fetch.local_path(fetch.s3_url(333, 1, "tess333-s0001_lc.fits"))
    t.write_bytes(fetch.local_path(fetch.s3_url(222, 1, "tess222-s0001_lc.fits")).read_bytes())
    seen = []
    real = blindtest.process_star
    monkeypatch.setattr(blindtest, "process_star", lambda tic, *a, **k: seen.append(tic) or real(tic, *a, **k))
    hunt.run("r1")
    assert seen == [333]  # only the errored star is redone
    assert not (run_dir / "errors.jsonl").exists()
    assert list(pd.read_csv(run_dir / "timing.csv").tic) == [111, 222, 333]


def test_select_builds_the_manifest_for_sectors_1_to_109(tmp_data, monkeypatch):
    scripts = tmp_data / "manifest" / "scripts"
    scripts.mkdir(parents=True)
    for n in range(1, 110):
        lines = [f"curl -o tess2018206045859-s{n:04d}-{t:016d}-0120-s_lc.fits https://x/y\n"
                 for t in (1, 2) if n <= 12 or t == 2 and n <= 30]
        (scripts / f"tesscurl_sector_{n}_lc.sh").write_text("".join(lines))
    write_manifest(tmp_data, {99: [1]})  # a stale partial manifest from an earlier `hunt manifest`
    monkeypatch.setattr(catalogs, "fetch_tic_params", tmag_table({1: 9.0, 2: 9.0}))
    out = hunt.select(min_sectors=10, max_tmag=13, limit=10, seed=1)
    assert out["n_stars"] == 2 and out["n_files"] == 12 + 30
    assert manifest.star_table(pd.read_parquet(tmp_data / "manifest" / "files.parquet")).tic.nunique() == 2
