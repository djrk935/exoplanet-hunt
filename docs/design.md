# ExoPlanet hunt: design

Built from [research-brief.md](research-brief.md). The verified findings with their sources are in [research-findings.json](research-findings.json).

## Intent

Find long-period planets that show only one or two transits in multi-sector TESS 2-minute light curves. NASA's automated search (SPOC TPS) requires at least two transits and an MES above 7.1, and QLP requires periods up to half the baseline. Signals with one transit, or two transits far apart, are therefore under-searched.

The user is the human vetter. Claude builds the search, the automated checks and the review page.

**First prove the method on a blind test:**
- Re-find known planets without looking at the answers.
- Reject the labelled false positives.
- Stay quiet on stars with no planets.

## Success criteria

**Blind test** (thresholds tuned once, on a separate calibration set, never on the test set):
- At least 90% of known planets recovered among those whose expected combined SNR is at least 15. Recovery is also reported as a function of SNR.
- At least 80% of TOIs labelled FP (false positive) or FA (false alarm) are failed or flagged by the checks, scored separately for FP and FA.
- At most 0.05 false alarms per star on stars with no known planet, and on flux-inverted copies of every light curve.
- Runtime per star is reported.

**Hunt:**
- A ranked list of candidates labelled NEW or NEW-BUT-TCE-EXISTS.
- Each candidate has a review page and an evidence report that the user can accept or reject.

## Scope

**In for version 1:**
- SPOC 2-minute light curves only.
- Mono, duo and periodic search.
- Checks 1–9 from the brief.
- Novelty matching against the TOI list, the CTOI list, the NASA archive's confirmed planets (`pscomppars`) and the SPOC TCE lists.
- A blind test, a hunt, and a review page.

**Non-goals for version 1:**
- FFI products (TESS-SPOC and QLP).
- Difference imaging from TPFs.
- Statistical validation with TRICERATOPS, which needs a separate Python 3.13 environment.
- Machine-learning classifiers.
- Injection-recovery at full scale (version 1 runs a small one, used only for calibration).

**Anti-goals (failure even if the code works):**
- Candidates that are momentum-dump, scattered-light or gap-edge artifacts.
- Calling a known object "new".
- Silent numeric failure: NaN values, masked `>f4` arrays, or debug builds.
- Thresholds tuned on the test set.

## Reporting (changed by research)

ExoFOP now only uploads community candidates (CTOIs) that have been published in refereed literature. RNAAS excludes open-data transit notes and is paused until January 2027.

So the end product is a standalone **evidence report** per candidate, containing:
- Identity.
- A dated novelty table.
- A table of each transit event: mid-time in BJD_TDB with its uncertainty, depth, duration, SNR, sector.
- The possible periods for duo candidates.
- The check plots.
- A ready ExoFOP row.

The user decides where it goes: Planet Hunters TESS, TSTPC, exofop-support, or a paper.

## Approaches considered

1. **Python + Rust search engine** *(chosen by the user).* Python handles data, checks, plots and review; Rust runs the single-event sweep and the period fold. Measured in research: a single sweep over 84 M windows takes 3.76 s in numpy, 0.18 s in Rust on one thread, and 0.03 s on eight.
2. **All Python** (numpy, astropy BLS, TLS). Simplest, but the single sweep at hunt scale takes hours.
3. **Wrap existing vetters** (LEO-Vetter, exovetter). Faster to start, but LEO-Vetter needs at least 3 transits (useless for singles), is GPLv3, and was tuned on QLP M dwarfs. Used only as a blind-test reference, never as a dependency.

## Architecture

The pipeline stages communicate through files, so any stage can be re-run alone:

```
catalogs ─► manifest ─► fetch ─► prepare ─► search (Rust) ─► check ─► novelty ─► review ─► decisions.json
```

### Data layout (`data/`, not version-controlled)

```
data/
  catalogs/YYYY-MM-DD/   toi.csv, ctoi.csv, pscomppars.csv, tce/…  (dated snapshots)
  manifest/              sector_NNNN.csv (tic, sector, filename), stars.parquet (tic → sectors)
  raw/                   mirrors S3 keys: tess/public/tid/sNNNN/…/*_lc.fits
  derived/lc/{tic}.npz   time f64, flux f64, flux_err f64, sector i16, detrended per window
  runs/{run_id}/         events.parquet, candidates.parquet, checks.parquet, review/
```

### Python package (`src/exoplanets/`)

| Module | Job |
|---|---|
| `timeconv.py` | The single place for time conversions: BTJD ↔ BJD_TDB (offset 2457000), Gaia TimeRef, HJD. `has_period(p)`; TIC IDs as int64 |
| `catalogs.py` | Download dated snapshots of the TOI, CTOI and `pscomppars` catalogs and the TCE stats; normalise TIC IDs and periods |
| `manifest.py` | Parse `tesscurl_sector_N_lc.sh`; rank stars by sector count |
| `fetch.py` | Anonymous S3 GETs, 4–8 threads, backoff, `.part` file plus Content-Length check, then rename |
| `prepare.py` | Read with `quality_bitmask='none'`; search mask 29375 and vetting mask 21183; per-sector normalisation; wotan biweight at windows {0.5, 1.0, 2.5, 3.5} d with `break_tolerance = w/2` and `edge_cutoff = 0`; write the npz |
| `search.py` | Wrap the Rust engine; red-noise SNR_D; build mono, duo and periodic candidates; numpy reference implementation |
| `checks.py` | Checks 1–9: gap/edge, momentum dump, background, shape BIC, size, density, centroid, odd/even and duo parity, secondary |
| `novelty.py` | Same-TIC match, then ephemeris match at P, P/2, P/3, 2P, 3P, then TCE match; assign a novelty label |
| `review/` | Static HTML per candidate (matplotlib PNGs) plus `server.py` (standard library), which saves keep/reject decisions to `decisions.json` |
| `blindtest.py` | Build the sample, hide the labels, score |
| `cli.py` | `uv run hunt <stage> …` |

### Rust engine (`src/lib.rs`, `src/kernels/`)

- **Bindings only in `lib.rs`.** Pure kernels take `&[f64]`. Versions: pyo3 0.30.1, numpy 0.30.0, rayon 1.12.0. Release builds only; benchmarks refuse to run on a debug build.
- **`single_box_search(t, r, ivar, durations, t0_step)`** returns, for each (t0, D), the sums a = Σ w·r and b = Σ w, reduced to the best value per t0 plus the top K events. Box template in version 1. Prefix sums in f64 on centred data.
- **`fold_search(a, b, t0_grid, periods)`** runs the periodic search on the same a and b arrays over the Ofir grid (`transitleastsquares.grid.period_grid`, oversampling 3, P from 0.5 d to span/2).
- **Input handling:** the Python wrapper fills masked values with NaN, casts to contiguous f64 and drops non-finite values. Rust re-checks (finite values, ivar > 0, sorted times) and raises `ValueError`; it never panics.
- **Tests:** results must match the numpy reference to 1e-9 relative, and astropy BLS `method='fast'` on periodic cases.

## Search details (from the brief)

- **Durations:** from 0.04 d in log steps of 1.1, with D ≤ w/3 for each detrending window. The longest window is 3.5 d, which keeps transits up to about 27 h.
- **Mono:** trigger at SNR_D ≥ 10, candidate at ≥ 15 (to be tuned). σ_D = 1.4826·MAD of D-length running means of out-of-transit residuals, taking the larger of the local (±3 d) and global values.
- **Duo:** two events in different sectors, each SNR ≥ 7 and combined ≥ 12, with depths within 2σ and durations within 20%. Enumerate P_n = ΔT/n, and drop any alias that predicts a transit on good data where no dip appears.
- **Periodic:** SDE ≥ 9, SNR_pink ≥ 7.1, at least 3 transits each with SNR ≥ 3. Signals with 2 or fewer transits go to the duo logic.
- **Gaps:** taken from runs of non-finite masked PDCSAP, not from TIME. Each event stores its distance to gaps, sector edges and momentum dumps.

## Blind test

**Sample** (fixed seed):
- 50 confirmed planet hosts (TFOPWG CP/KP) with SPOC 2-min data in at least 2 sectors.
- 50 stars with no planet: SPOC 2-min data, no TOI, CTOI or archive planet, and a Tmag distribution matched to the hosts.
- 50 FP-labelled TOIs and up to 50 FA-labelled TOIs.
- At most 6 sectors per star, about 2 GB in total.
- A separate **calibration set** of the same shape, used to tune thresholds before the test set is ever scored.

**Blinding:** the search reads only TIC IDs. Labels are joined only in `score`.

**Recovery rules:**
- Periodic: period within 1%, or a 2:1 or 1:2 match, plus an epoch match.
- Single: |Δt0| < 0.5·T14.

## Novelty matching rules

The codes in `novelty.py` refer to these rules.

- **R13, precedence:** when known rows cover every event, the label is the strongest of them: KNOWN-PLANET, then KNOWN-EB/FP, then KNOWN-CANDIDATE. NEW-BUT-TCE-EXISTS means known rows and TCEs together cover every event. Anything else is NEW.
- **C1, harmonics:** a candidate at m = 2 or 3 times a catalog period has a subset of that row's transits, starting on any cycle. It is tested on the row's own period grid. At m = 1/2 or 1/3 it is tested on the m·P grid.
- **R38a, singles:** each event of a single or duo transit matches a row on its own.
- **R62, periodic:** a periodic candidate matches a row when every event fits at one multiplier. Otherwise each event is tried at m = 1, so one periodic signal made of two known planets' transits is still known.
- **R62a, timing errors:** the match window widens by 3σ of the catalog's predicted transit time at that cycle, capped at 0.1 of the grid step. For a single or duo event, a fit that needs the widening counts only when the 3σ is at most 0.02 P. If the catalog is looser than that, the event is *unresolved*: it is never counted as known, and the review page says "may be X". A cap-sized window would catch about 23% of random single events on a loosely timed 10-day TOI. A periodic candidate has already matched the period within 1%, so a chance phase match is unlikely, and its widened fits count up to the cap. For single events, the cap now only sets how wide the unresolved window is.
- **R62b, duration gate:** a candidate's duration must be within 0.5–2× the row's, except at m = 1 for a periodic candidate whose every event fits.
- **R62c, overlaps:** a single or duo event whose box only overlaps a known row's predicted transit is shown as a warning. It never makes the candidate known.
- A missing timing-error column prints a warning, because it turns the widening off for that whole catalog.

## Hunt

1. Pick stars from the manifest with at least 10 sectors and Tmag ≤ 13.
2. Start with about 1,000 stars (about 26 GB), all sectors.
3. Keep only events labelled NEW or NEW-BUT-TCE-EXISTS that pass the checks (or are only flagged).
4. Rank them by SNR and check results, and send them to review.

## Decisions taken as Claude's calls (can be reversed)

- SPOC 2-min data only in version 1. The disk has 168 GiB free, and a full hunt could reach 150 GB.
- A box template in Rust. Limb-darkened fits happen only in Python, during the checks.
- LEO-Vetter is a reference only; the checks are reimplemented from the papers.
- The review page uses standard-library Python and static HTML, with no web framework.
- A small injection-recovery run (about 200 injections) for calibration in version 1; the full 1,000–3,000 later.
- `data/` stays out of any version control.
