# ExoPlanet Research Brief (2026-12-22)

**Scope.** Blind test (~50 planet hosts, ~50 non-hosts, labelled TOI FP/FA), then a single/duo-transit hunt in multi-sector TESS stars. Python 3.12 (lightkurve 2.6.0, astropy 8.0.3, numpy 2.5.5, TLS 2.3.0, wotan 2.1.2, astroquery 0.4.12) plus Rust (PyO3, maturin 1.17, rustc 1.100). M1 Pro (6P+2E cores), 16 GB.

**Headline correction.** ExoFOP now accepts CTOIs only for candidates published in refereed literature. "User submits a CTOI" becomes "user sends a vetting dossier to a group with upload rights, or publishes" (§4).

## 1. Search strategy

**Niche.** SPOC TPS needs MES > 7.1 and ≥ 2 transits; QLP needs pink-noise SNR > 9 over P ≤ half the baseline (Guerrero 2021 §5.1, §5.2.1). Singles still leak in as 109 Period = 0 TOIs (§8.1): under-served, not empty.

**One single-event pass, three searches.** On r = y − 1, w = 1/σ², per (t0, D): a = Σ w·s·r, b = Σ w·s²; depth = a/b, SNR = a/√b.
- **Mono:** local maxima of SNR.
- **Duo:** event pairs in different sectors, SNR = (a_i + a_j)/√(b_i + b_j). Periodic grids cannot do this: TLS P_max = span/2, so P = ΔT is never searched.
- **Periodic:** fold a, b on the Ofir grid (`transitleastsquares.grid.period_grid`, oversampling 3, P 0.5 d to span/2): 32,307 periods at 274 d, 258,178 at 2000 d. Never astropy autoperiod (48.07 M periods on 1,971 d vs 184,053).
- Durations from 0.04 d, log step 1.1; t0 step max(2 min, 0.05·D).

**Detrending.** wotan biweight or hspline; always pass `window_length` (None silently becomes 2 d); break_tolerance = w/2, edge_cutoff = 0. Windows {0.5, 1.0, 2.5, 3.5} d, D ≤ w/3, best SNR per event. The 3.5-d window (or a GP baseline) is required: max T14 is 18.1–21.8 h for the Sun at P = 1000 d and 24.4–26.9 h for an R = 2, M = 1.2 star at 365 d; w ≈ 3·T14 recovered all 100 lowest-SNR Kepler planets, a fixed 1.65 d only 87% (Hippke 2019 §4.6). Multi-window searches matched GP-based nuance (~61%) on PLATO sims (Talens 2026; window details (unverified)).

**Gaps** come from runs of non-finite masked PDCSAP, not TIME: S97 has no TIME gap > 0.3 d but scattered-light NaN blocks of 3.2–3.9 d. Store each event's distance to gaps, edges and momentum dumps; down-weight within 0.5·w of a gap and refit locally.

**Significance.** TLS `snr` = depth/std(out)·√N_in is white-noise only; use `snr_pink_per_transit`. Primary: SNR_D = depth/σ_D, σ_D = 1.4826·MAD of D-length running means of out-of-transit residuals, max(local ±3 d, global) (Pont 2006). TLS FAP (SDE 7 → 0.94%, 9 → 0.016%, floor 8e-5 from SDE ≈ 9.04) is a ranking only.

**Starting thresholds** (project choices; calibrate to ≤ 0.05 false alarms/star on non-hosts plus flux-inverted copies of every light curve):
- Periodic: SDE ≥ 9, SNR_pink ≥ 7.1, ≥ 3 transits each SNR ≥ 3; ≤ 2 transits go to duo logic.
- Mono: trigger SNR ≥ 10, candidate 15–20 (TIaRA suggests 20); ≥ 3 consecutive 30-min bins below 3 MAD.
- Duo: each SNR ≥ 7, combined ≥ 12, depths within 2σ, durations within 20%; enumerate P_n = ΔT/n, drop aliases predicting a transit on good data with no dip.

**Injection-recovery.** Inject into raw PDCSAP, run everything. 1,000–3,000 per star class: P log-uniform 20–1000 d, b in [0, 0.9], Rp/R* for SNR 5–40, u = [0.4804, 0.1867], model `transitleastsquares.transit_model.light_curve` (batman absent). Recovered: |Δt0| < 0.5·T14 (single); P within 1% or 2:1/1:2 (periodic). Expect < 1% of raw triggers to survive (Hawthorn: 9,718 → 85).

## 2. False-positive checks

Read with `quality_bitmask='none'`, mask downstream. Vetting mask 21183 (default 17087 | 4096 scattered light); search mask 29375 (adds 8192). Bit-4096 cadences are NaN in PDCSAP but finite in SAP (S97), so every SAP/SAP_BKG check must mask 4096 and 2048. "Flag" = shown to the vetter. Cheapest first:

| # | Check | How | Starting threshold |
|---|---|---|---|
| 1 | Gap/edge | masked-PDCSAP runs | flag mid-time within 2·T14 of a gap > 0.3 d or edge, or > 25% in-transit cadences missing |
| 2 | Momentum dump | QUALITY bit 32 | flag dump within t0 ± T14 (TOI-1759.01, now CP, once failed from a dump glitch) |
| 3 | Background | SAP_BKG vs median over ±3·T14 | flag > 3σ coincident or ≥ 30% of deficit (derived); SkyBoT ≥ 10′ cone as hint (geocentric only) |
| 4 | Shape BIC | ±5 d, 10–30-min bins; transit vs step, box, outlier, GP | pass only if transit has lowest BIC (FM16); LEO SHP > 0.6, ASYM > 8 fail |
| 5 | Size | fit k, b with ρ* prior | fail Rp > 22 R⊕ or k + b > 1.5; flag k + b > 1, 8–22 R⊕, CROWDSAP < 0.8 |
| 6 | Density | P_est = 365.25 d·ρ*·(T14/13 h)³/((1+k)² − b²)^1.5 | multi: LEO q_circ/q_obs < 0.6; single: flag P_est < P_cov/8 (derived), GIANT |
| 7 | Centroid | MOM_CENTR1/2; σ by sliding window (formal errors 2–6× low); offset = Δc·(1/δ_SAP − 1)·21.11″ ⊕ 2.5″ | flag S > 3 and > 10.5″, fail > 15″; weak at 1000 ppm (σ ≈ 10″) |
| 8 | Odd/even, duo parity | abs(δ1 − δ2)/√(σ1² + σ2²), red-noise σ | fail > 3 (TLS's version sums σ: use 2.12) |
| 9 | Secondary | other dips 0.5–2·T14 anywhere; phase 0.5 per alias | SNR > 3; fail δ_sec > 0.1·δ_pri or A_g > 1 |

Centroid offsets use SAP depth; radii use PDCSAP (crowding-corrected). LEO-Vetter 1.2.0 (GPLv3) is the blind-test reference only: it needs ≥ 3 transits and was tuned on QLP M dwarfs; reimplement, do not copy. TRICERATOPS 1.1.0 needs a separate Python 3.13 env (validated: FPP < 0.015, NFPP < 1e-3).

## 3. Data strategy

- **Access:** MAST redirects to S3: `https://stpubdata.s3.amazonaws.com/tess/public/tid/s{NNNN}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/{file}`, t = f"{tic:016d}". Anonymous, no boto3. Never `lk.search_lightcurve` per star (one search took 57 s (unverified)).
- **Manifest:** parse ~110 `tesscurl_sector_{N}_lc.sh` scripts with `tess(\d{13})-s(\d{4})-(\d{16})-(\d{4})-s_lc\.fits`; rank TICs by sector count. Store etag, data_rel, procver (reprocessing reuses filenames).
- **FFI fallback:** TESS-SPOC then QLP (Tmag ≤ 13.5; 1800/600/200 s by cycle). S3 lags MAST (TESS-SPOC to s0081, QLP to s0098): fall back to `https://archive.stsci.edu/hlsps/<name>/<path>`. QLP: pass `flux_column` (kspsap_flux S1–55, det_flux S56+), apply its low-precision bit yourself, use v02 for S74–79.
- **Downloads:** 4–8 parallel GETs with backoff; write `.part`, check Content-Length, rename. Set `lk.conf.cache_dir` (lightkurve trusts any existing file).
- **Layout** `data/`: raw/ mirroring remote keys, manifest/, dated catalogs/, derived/lc/{tic}.npz (f64 time, f32 flux) as Rust input.
- **Budget:** hunt of 2,000–3,000 stars × 25 sectors is 30–150 GB against 168 GiB free: cap stars, use FFI products where adequate, TPFs (49 MB/sector) on demand.
- **Stellar:** `Catalogs.query_criteria(catalog='Tic', ID=[...])` (TIC v8; 500 IDs in 0.8 s); keep rad, mass, rho, lumclass, contratio, Gaia DR2 id; flag null rad. CDPP keywords on every sector (unverified).
- **Targets:** by sector count. The LMC lies inside the southern CVZ: expect blends. Benchmark on TOI-700 (TIC 150428135, 37 sectors).
- **Labels:** positives TFOPWG CP/KP; negatives FP and FA scored separately; exclude PC/APC and CTOI hosts from non-hosts.

## 4. Novelty check and reporting

Convert all epochs to full BJD_TDB in one function (BTJD = BJD − 2457000; Gaia TimeRef = JD − 2455197.5; VSX is HJD). `has_period(p) = notna(p) and p > 0`. TIC as int64 (the Archive returns 'TIC 123').

Steps, labelling NEW, NEW-BUT-TCE-EXISTS, KNOWN-PLANET, KNOWN-CANDIDATE or KNOWN-EB/FP (only the first two reach review):
1. Same TIC in the TOI CSV (period-0 TOIs matched by epoch within D/2), CTOI CSV (5,139 rows, 936 without period), all 6,488 pscomppars planets (any tran_flag), and `target.php?id=<TIC>&json`.
2. Ephemeris match at P, P/2, P/3, 2P, 3P.
3. SPOC TCE bulk CSVs (s0001–s0109 plus multi-sector), ticid plus epoch.
4. EBs: Prsa 2022, Kostov 2025 (table location unknown), Gaia DR3 `non_single_star & 4`, Class 'ECL', VSX Type.
5. ~2′ cone for neighbour EBs (Coughlin 2014).
6. Eisner 2021 and Hawthorn 2024 tables.

Use `Vizier(row_limit=-1, vizier_server='vizier.cfa.harvard.edu')`; CDS returned 404 today.

**Reporting.** RNAAS excludes open-data transit notes and is paused until January 2027. Routes: exofop-support@ipac.caltech.edu, TSTPC or Planet Hunters TESS, TFOP membership, or a paper. Each candidate gets a standalone dossier: identity, dated novelty table, per-event table (T0 BJD_TDB ± σ, depth, duration, SNR, sector), duo aliases, LATTE-style plots (PDCSAP/SAP, event fits, SAP_BKG, centroids, difference image, secondary search), and a ready ExoFOP row (flag=newctoi, disp=PC, notes ≤ 120 characters).

## 5. Rust engine

- **Crates:** pyo3 0.30.1, numpy 0.30.0 (bump together), rayon 1.12.0.
- **Cargo:** `crate-type=["cdylib","rlib"]`; drop the uv template's `extension-module` and `abi3-py39` features; release `lto="fat"`, `codegen-units=1`.
- **pyproject:** maturin build backend, `module-name="exoplanets._core"`, `python-source="src"`, and `[tool.uv] cache-keys` covering pyproject.toml, src/**/*.rs, Cargo.toml and Cargo.lock (otherwise uv never rebuilds).
- **Layout:** src/lib.rs bindings only; src/kernels/ pure Rust over `&[f64]`; src/exoplanets/ Python wrappers; tests/test_parity.py.
- **Builds:** release only (debug is 3–6× slower). Export `DEBUG_BUILD`; benchmarks refuse when true.
- **Inputs:** lightkurve flux is a masked '>f4' array. The wrapper fills with NaN, casts to contiguous f64 and drops non-finite values. Rust re-validates (finite, ivar > 0, sorted t) and returns `PyValueError`, never panics: one NaN silently zeroes astropy BLS.
- **Numerics:** f64 prefix sums on centred data (f32 errors ~1%).
- **Threads:** borrow slices under the GIL, then `py.detach` with rayon over independent units, so output matches single-thread.
- **API:** `single_box_search` returns per-T0 maxima plus top-K (the full grid is 681 MB/star); `bls` returns astropy's 7-tuple.
- **Speed (idle best case):** single sweep over 84 M windows: numpy 3.76 s, Rust 0.18 s (1 thread), 0.03 s (8). BLS matches astropy C on 1 thread, ~5× on 8.
- **Verification:** parity mode vs astropy BLS `method='fast'` (a std-only port matched to 3.6e-14); single sweep vs brute-force numpy and TLS `single_events_white` with a box template, T0 grid offset to avoid ties; TLS reference `backend='numba'`, compared on recovery outcomes only.
- PyO3 binding layer not yet built here (unverified).

## 6. Risks and traps, ranked

1. **Reporting route closed:** line up a collaborator or paper first.
2. **Single-transit impostors:** scattered-light edges, momentum dumps, asteroids.
3. **Silent search failure:** NaN, '>f4', masked arrays, debug builds.
4. **False "new":** epoch offsets, period-0 TOIs, TIC types.
5. **Long transits erased** by short or default windows.
6. **Uncalibrated thresholds;** white-noise FAP.
7. **Duo aliases** missed by periodic grids.
8. **Biased blind test:** CTOI hosts in negatives; FP set mostly short-period EBs.
9. **Disk** (up to 150 GB).
10. **Blends** in the southern CVZ; weak centroid test.
11. **Dependency traps** (triceratops, QLP, S3 lag).

## 7. Open questions

1. Is PDCSAP NaN on bit-4096 cadences in all sectors? Did Cycle 8 change sector length (S97 spans 54.6 d)?
2. Calibrated values for every derived threshold.
3. Box or limb-darkened templates in Rust?
4. Real runtime on TOI-700; rayon scaling; build time.
5. Per-point exposure array for mixed cadences?
6. Automatic TPF difference imaging for shallow survivors?
7. Star count and product mix from the manifest.
8. Which reporting route; any ExoFOP exception for TFOP or TSTPC?
9. LEO-Vetter: runtime dependency or reimplementation?