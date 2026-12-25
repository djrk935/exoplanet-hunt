# Blind test report

The method is scored against the targets in [design.md](design.md) ("Success criteria"). The test set was run once and scored once, at commit `ae9fd3a`. **No threshold changed after it** (rulings R57 and R61 in the project ledger). One later code fix changes vetting and the novelty fixes change labels; both are described under [Changes after the blind test](#changes-after-the-blind-test). The scored numbers describe `ae9fd3a`. The hunt code merged later (`d5f11fc`, `e203350`) changes no search, check or scoring logic.

## Summary

- The test set **met 2 of the 5 targets and missed 3**: planet recovery (0.809 against 0.90), FA rejection (0.667 against 0.80) and false alarms per inverted copy (0.062 against 0.05).
- The calibration set, run at the same commit with the same thresholds, met all 5. The gap is real in the counts but small-sample: see Limits.
- Of the 9 known planets at expected SNR >= 15 that were not recovered, 6 were found and then failed by a vetting check; 3 were not found.
- 12 of 192 inverted copies produced a candidate that did not fail (all 12 were flagged, none passed).
- The hunt has not been run. It waits for the owner's decision (ruling R58).

## Terms

- **Expected SNR**: for a catalog planet, `depth / local scatter x sqrt(transits covered by good data)`. Depth and duration come from the catalog; scatter is measured on the star's own data at the true transit times. It is what a detection could reach in these sectors, not a pipeline output.
- **FP and FA TOIs**: TESS Objects of Interest that follow-up dispositioned as false positive (a real signal that is not a planet, such as an eclipsing binary) or false alarm (not an astrophysical signal).
- **Flux-inverted copy**: the same light curve flipped about 1, so transits become brightenings. A search must find nothing in it. Every star was run twice, normal and inverted.
- **Mono, duo, periodic candidate**: mono is one transit-like event with no period. Duo is two events that fit one planet, with the period ambiguous (a list of aliases). Periodic is three or more transits at one period.
- **Pass, flag, fail**: the verdict of nine checks. Fail if any check fails, else flag if any check flags, else pass. A skipped check changes nothing.
- **Found, recovered**: a planet is found if some candidate matches it (period within 1%, or 2:1 or 1:2, plus an epoch within T14/2; single events within T14/2). It is recovered if a matching candidate is not fail.
- **FA per star**: candidates whose verdict is not fail (pass or flag) on a star with no known planet, or on an inverted copy.
- **FP and FA rejection**: among FP (or FA) TOIs that produced a matching candidate, the share where every matching candidate is fail or flag. A TOI with no candidate is "undetected" and is not in the denominator.

## Targets

| target | goal | calibration (`calib-verify-20261224`) | blind test (`test-20261224`) | test status |
|---|---|---|---|---|
| recovery, expected SNR >= 15 | >= 0.90 | 0.951 (39/41) | 0.809 (38/47) | missed |
| FP rejection | >= 0.80 | 0.912 (31/34) | 0.900 (27/30) | met |
| FA rejection | >= 0.80 | 1.000 (8/8) | 0.667 (4/6) | missed |
| FA per null star | <= 0.05 | 0.020 (1/50) | 0.020 (1/50) | met |
| FA per inverted copy | <= 0.05 | 0.036 (7/192) | 0.062 (12/192) | missed |
| runtime per star | reported | median 9.15 s | median 7.70 s | see Runtime |

Distance to the goals on the test set: recovery needed 43 of 47 (38 reached); FA rejection needed 5 of 6 (4 reached); inverted copies allowed at most 9 (0.05 x 192 = 9.6), 12 occurred.

Other counts:

| | calibration | blind test |
|---|---|---|
| stars (each with an inverted copy) | 192 | 192 |
| planets scored (CP or KP) | 51 | 63 |
| recovery overall / found overall | 0.824 (42/51) / 0.843 (43/51) | 0.651 (41/63) / 0.778 (49/63) |
| FP TOIs: detected / undetected | 34 / 16 | 30 / 20 |
| FA TOIs: detected / undetected | 8 / 35 | 6 / 36 |
| errors | 0 | 0 |

Rejection rates leave out undetected TOIs. 20 of 50 FP TOIs and 36 of 42 FA TOIs in the test set produced no candidate at all; the rates describe only the rest.

## Recovery against expected SNR

Real planets, recovered / planets:

| expected SNR | calibration | blind test |
|---|---|---|
| 0-7 | 0 / 3 | 0 / 0 |
| 7-10 | 0 / 1 | 0 / 5 |
| 10-15 | 3 / 6 | 3 / 11 |
| 15-30 | 5 / 6 | 10 / 15 |
| 30+ | 34 / 35 | 28 / 32 |

Injected planets (200 injections into the 50 calibration null stars, `inject-verify-20261224`; P log-uniform 20-1000 d, b in [0, 0.9], target SNR 5-40). "Planet-sized" means implied radius at most 22 Earth radii; the recipe draws SNR regardless of size, so some injections on large stars are not planets. Planet-sized counts come from the tuning evaluation, which the verification run reproduced exactly for the all-injection figures.

| expected SNR | injections | found | recovered | planet-sized recovered |
|---|---|---|---|---|
| 0-7 | 7 | 0.000 | 0.000 | 0 / 7 |
| 7-10 | 21 | 0.095 | 0.048 | 1 / 20 |
| 10-15 | 29 | 0.069 | 0.034 | 1 / 27 |
| 15-30 | 67 | 0.657 | 0.478 | 32 / 58 |
| 30+ | 76 | 0.947 | 0.737 | 55 / 65 |
| all | 200 | 0.600 | 0.450 | 89 / 177 |

At SNR >= 15, recovery is 88 of 143 injections (0.615) and 87 of 123 planet-sized (0.707). There is no design target for injection recovery. 176 of the 200 injections have a single transit in the data, 13 have two, 11 have three or more. At SNR >= 15 the single-transit injections were recovered 77 of 124 times (computed from `injections.csv`).

Below expected SNR 15 almost nothing is recovered, in either set.

## Runtime

One "star" in `timing.csv` is: prepare (read and detrend up to 6 sectors), search, checks, novelty, **and the same search and checks on the flux-inverted copy** (column `invert_s`). Downloads have no column.

| blind test, 192 stars | median | 90th percentile | mean |
|---|---|---|---|
| per star, with inverted copy | 7.70 s | 29.15 s | 14.22 s |
| per star, without inverted copy (total minus invert) | 5.16 s | 20.40 s | 8.25 s |

Stage medians: prepare 0.763 s, search 3.18 s, checks 0.329 s, novelty 0.0008 s, invert 2.39 s. The slowest star took 226.6 s. The inverted copy is 42% of the summed time. The summed per-star time is 45.5 min; the run log shows 47 min 6 s wall time (04:01:25 to 04:48:31). The calibration verification run has median 9.15 s and 90th percentile 31.23 s.

At the test mean, 1,000 stars would take about 4 hours with inverted copies (2.3 hours without). Hunt stars have 10 or more sectors against at most 6 here, so this is a lower bound; it was not measured.

## How the thresholds were set

**Data.** Tuned only on the calibration set (`calib-perm-20261224`, 192 stars) and 200 injections (`inject-perm-20261224`), both run with deliberately permissive cuts (`mono_candidate` 10.0, `duo_combined` 9.8) so that tuning could move cuts both ways. The test set was never read during tuning. The tuning code refuses any other run.

**Objective (R48).**
1. At most 0.05 false alarms per null star and per inverted copy, aiming for 0.04 unless that cost more than 5 points of planet-sized injection recovery at SNR >= 15.
2. Calibration planet recovery at SNR >= 15 at least 0.90, FP and FA rejection at least 0.80.
3. Then maximise planet-sized injection recovery at SNR >= 15, then overall. Prefer the simpler rule set within 2 points.

**Chosen values** (all others keep their defaults):

| key | value | meaning |
|---|---|---|
| `mono_candidate` | 10.5 | lowest cut with at most 0.04 FA per star |
| `duo_combined` | 9.8 | the floor; higher cuts only lose injections |
| `chk_edge_fail_t14` | 0.25 | gap_edge fails an event within 0.25 T14 of a gap or sector edge (was flag-only) |
| `chk_sec_consistent_z` | 0 | secondary check: see below |
| `chk_density_max_duty` | 1/3 | density check fails a periodic or duo candidate with duration / period > 1/3 |

**Duty-cycle rule (R49).** D/P > 1/3 needs a/R* < 1.155 (1 + k) at b = 0, an orbit skimming the star, so the value is fixed by geometry, not tuned. In the calibration data it touches exactly 10 of 288 stored candidates with a period: the 8 non-fail inverted periodic false alarms (P 0.60-0.74 d), one already-failed inverted candidate, and TOI-1418.01 (FA-labelled, had passed). It touches no injection and no planet. Before it existed, meeting the inverted-copy limit forced `mono_candidate` 18.5 and planet-sized recovery at SNR >= 15 fell to 54/123; with it, 87/123.

**`chk_sec_consistent_z` = 0 (R51).** At 0 the secondary check becomes a uniqueness test: a mono or duo fails when another significant unexplained dip lies outside the allowed range. The alternative (z = 3, with `mono_candidate` 14.0 and `duo_combined` 17.5) recovers 71/123 planet-sized injections at SNR >= 15 against 87/123, and 38/41 calibration planets against 39/41. Every duo under combined SNR 17.5 would be lost, against the project's aim of one- and two-transit planets. z = 0 was kept. **Its named cost:** planets with an equal-depth second dip (a double transit in one sector, a sibling planet of similar depth) can fail. R51 judged this rare in the hunt's 10-plus-sector stars. TOI-7510.03 below is a case of it in the test.

**Trade-off the grid showed.** The grid has 41,328 threshold sets. Calibration planet recovery and FP and FA rejection met their limits in every set, so the choice was between false alarms and injection recovery. Planet-sized injections recovered at SNR >= 15 (of 123), with the other four chosen values fixed:

| `mono_candidate` | null FA (of 50) | inverted FA (of 192) | planet-sized recovered |
|---|---|---|---|
| 23.5 | 1 | 0 | 45 |
| 18.5 | 1 | 1 | 54 |
| 14.5 | 1 | 3 | 70 |
| 13.0 | 1 | 4 | 76 |
| **10.5 (chosen)** | 1 | 7 | 87 |
| 10.0 | 2 | 11 | 88 |

Lowering to 10.0 gains one injection and breaks the inverted limit (11/192 = 0.057). The nearest false alarm below the chosen cut sits at SNR 10.35 (null) and 10.29 (inverted), so there is almost no margin under 10.5. The loose, untuned run recovered 94/123.

**Smoke test.** TOI-700 (6 sectors, default thresholds): no errors. One candidate, periodic at P 16.0512 d, SNR 21.0, verdict pass, labelled a known planet (TOI-700 c). Planets b (2.3 per transit, below the 3.0 per-transit floor) and d (expected SNR 10.3) were not found; e (expected SNR 6.0) was below reach. The inverted copy had 0 candidates. 37.7 s per star.

## Failure examples

The checks that decided each case are named. Diagnosis was read from the stored candidates and check notes of the scored run; nothing was re-run or re-scored.

### Known planets at expected SNR >= 15 not recovered (9 of 47)

| planet | P (d) | exp. SNR | outcome | deciding check |
|---|---|---|---|---|
| TOI-7510.01 | 11.53 | 25.7 | not found (see below) | epoch rule |
| TOI-7510.03 | 48.86 | 23.2 | mono, fail | `secondary`: a dip 1.28-1.50 times the primary elsewhere on the star |
| TOI-1838.01 | 2.175 | 154.1 | periodic, fail | `odd_even`: depths 9866 and 11641 ppm, caused by a corrupt sector (see below) |
| TOI-1278.01 | 14.48 | 60.6 | periodic, fail | `size`: k 0.324, b 1.19 (grazing fit) |
| TOI-186.01 | 35.61 | 49.8 | periodic, fail | `size`: k 0.285, b 1.23 (grazing fit) |
| TOI-561.02 | 0.447 | 28.5 | periodic, fail | `secondary`: phase-0.5 dip 0.96 of the primary, implied albedo 18.9 > 1 |
| TOI-174.01 | 17.67 | 35.7 | periodic, fail | `secondary`: phase-0.5 dip 0.12 of the primary, implied albedo 163.9 > 1 |
| TOI-4544.01 | 8.20 | 15.7 | not found | only 5 duo candidates, all fail (`gap_edge` on all; `secondary` on two) |
| TOI-783.01 | 8.11 | 25.5 | not found | only one duo candidate, fail on `shape` (local step) |

- **TOI-7510.01 (scorer strictness).** The star has a passing periodic candidate (`118798035-periodic-4158.317`, P 11.562 d, SNR 28.2, four events, every check pass) against the catalog's 11.532 d. The period test passes (0.27% apart, limit 1%). The epoch test fails: the candidate's first two transit times are 0.215 and 0.185 d from the catalog ephemeris, and the limit is T14/2 = 0.100 d. The catalog epoch lies about 27 periods before the data, so a catalog period error of only 0.008 d (0.07%) would shift the prediction by the measured 0.2 d; the candidate may well be this planet. The scored number stays. Counting it would give 39/47 = 0.830, still under 0.90.
- **TOI-7510.03.** The "elsewhere" dip is TOI-7510.02's transit, which the pipeline recovered as a flagged mono on the same star. TOI-7510.02 is the deeper of the two (5,726 against 4,221 ppm); each planet's transit looks like an unexplained eclipse to the other's candidate. This is the cost R51 named.
- **TOI-1838.01.** As run, the signal at SNR 154 failed `odd_even` on depths of 9,866 and 11,641 ppm. The cause, found after the blind test, was the data, not the check: sector 50 of this star has negative SPOC flux (median good PDCSAP about -240,000 e-/s), which the pipeline normalised into a sign-flipped light curve. The search dropped those cadences, but vetting used them. With that sector skipped, `odd_even` measures 11,156 and 10,972 ppm and the verdict is flag (see [Changes after the blind test](#changes-after-the-blind-test)).
- **TOI-1278.01, TOI-186.01.** The transit-shape fit prefers a grazing orbit with a large planet (k + b above 1.5 fails). Both are catalog planets with well-measured transits (depths 9,619 and 1,398 ppm).
- **TOI-561.02, TOI-174.01.** Both fail on a dip at phase 0.5 read as a secondary eclipse. TOI-561.02 is an ultra-short-period planet with a 294 ppm transit. Whether z = 0 caused either failure was not tested.
- **TOI-4544.01, TOI-783.01.** The search emitted only long-period duos for these stars and the vetting failed them. The 8-day periodic signal was not emitted.

In the calibration set the two misses at SNR >= 15 were TOI-7394.01 (found, failed) and TOI-6054.01 (not found).

### FA TOIs that passed (2 of 6 detected)

- **TOI-4112.01**: periodic candidate at P 10.716 d, SNR 16.9, 14 events. Verdict pass.
- **TOI-4006.01**: periodic candidate at P 3.049 d, SNR 28.6, 23 events. Verdict pass.

Both stars lack a TIC radius and density, so `size` and `density` were skipped (and, for TOI-4006.01, the albedo part of `secondary`). The other seven checks passed. The pipeline had nothing against these candidates, which is how a false alarm passes. The four rejected FA TOIs: TOI-1276.01 fail (`size`, `density`, `secondary`), TOI-1791.01 fail (`gap_edge`); for TOI-2231.01 and TOI-4583.01 the periodic candidate is only flagged (`size`), while their duo candidates fail (22 and 2 duos). Two of the four rejections rest on a size flag on the periodic candidate.

Not counted in the rate: 3 FP TOIs also passed (TOI-133.01, TOI-5962.01, TOI-792.01).

### False alarms on null stars and inverted copies

- **Null stars (1 of 50).** `178878436-mono-4024.285`, a mono at SNR 19.7, verdict flag (`gap_edge`, `momentum_dump`, `centroid` flags).
- **Inverted copies (12 of 192).** All 12 are flag, none pass. Kinds: 8 mono, 3 periodic, 1 duo. SNR 10.3 to 50.8; 5 are below 12 and 5 are at 19.7 or above. Flags: `size` on 10, `gap_edge` on 5, `density` on 4, `shape`, `centroid` and `momentum_dump` on 3 each. By star: 3 are copies of planet hosts, 5 of FA-TOI stars, 3 of FP-TOI stars, 1 of a null star.
- The strongest is `304512882-mono-1715.539` (a null star's copy), SNR 50.8, flagged by `momentum_dump`, `shape` and `size`, none of which fails. A host copy, `14770122-periodic-2507.317`, has P 3.544 d, the star's known planet period, at SNR 21.5; it was not diagnosed.
- None of the 12 fails a check. The three periodic ones have duty cycles of 0.041 or less, so the duty-cycle rule cannot reach them. A flag does not remove a candidate from the review list.

## Limits

**What the failures show.**
- Vetting, more than search, cost the recovery target: 6 of the 9 misses were found and then failed, 3 by `secondary`, 2 by `size`, 1 by `odd_even` (that one caused by a corrupt sector, not by the check). Each check fails a signal on one measurement.
- The `size` check fit a grazing orbit (b above 1.2) to two real planets and failed both.
- A pass is weaker when stellar parameters are missing: both passing FA TOIs had `size` and `density` skipped.
- Flags are not rejection. All 12 inverted-copy false alarms would reach the hunt's review list.

**Calibration to test.** The thresholds were chosen on the calibration data, 41,328 sets against 51 planets and 192 stars, so its figures are the optimistic ones. The test figures are the honest estimate. The sizes behind them are small. Exact 95% intervals (Clopper-Pearson, computed from the counts):

| measure | calibration | blind test |
|---|---|---|
| recovery, SNR >= 15 | 39/41: 0.835-0.994 | 38/47: 0.667-0.909 |
| FA rejection | 8/8: 0.631-1.000 | 4/6: 0.223-0.957 |
| FA per null star | 1/50: 0.001-0.106 | 1/50: 0.001-0.106 |
| FA per inverted copy | 7/192: 0.015-0.074 | 12/192: 0.033-0.107 |

The recovery goal of 0.90 lies inside the test interval, and 0.05 lies inside the inverted-copy interval. The data do not rule out meeting either goal. They also do not show that the goals are met: the point estimates miss. 39/41 against 38/47 has a Fisher exact p-value of 0.056. The FA rejection rate rests on 6 TOIs: one more rejected FA TOI would have made it 5/6 = 0.833, and one more pass would have made it 3/6 = 0.500 (now 4/6 = 0.667).

**What the real planets test.** Of the 47 test planets at SNR >= 15, 40 have P < 20 d (33 recovered) and 7 have P >= 20 d or no period (5 recovered). The project's aim is single and double transits, which the injections cover (88% single-transit). Across all injections, recovery at SNR >= 15 was 0.615 (0.707 planet-sized), far below the 0.90 target set for the real planets. The real-planet figure should not be read as the rate for the hunt's target population.

**Injection limits.** The 200 injections went into the same 50 null stars used for tuning, so injection recovery is in-sample.

**TOI-700.** The smoke test found one of four known planets; it is a pipeline check, not a statistic.

**Period grid.** The periodic search's grid starts at about 0.60 d, while design.md says periods from 0.5 d. A planet with a shorter period can be found only at a multiple of it, as TOI-561.02 (P 0.447 d) was found at 0.894 d.

## What this means for a hunt

Measured false-alarm rates, scaled to 1,000 stars (per star, candidates that are pass or flag; rate x 1,000):

| source | rate | per 1,000 stars | 95% interval |
|---|---|---|---|
| null stars, test | 1/50 = 0.020 | 20 | 1-106 |
| inverted copies, test | 12/192 = 0.062 | 62 | 33-107 |
| inverted copies, calibration | 7/192 = 0.036 | 36 | 15-74 |

The design limit of 0.05 is 50 per 1,000. The test stars had at most 6 sectors; hunt stars have 10 or more, giving the search more data per star and more chances for a false alarm. That effect was not measured. Each of these false alarms would be a candidate for the owner to vet. All 12 inverted-copy false alarms in the test were flag verdicts.

**Download.** A 1,000-star hunt drawn at random from the 26,732 manifest stars with 10 or more sectors downloads about 39 GB (mean 20 sectors per star at 1.96 MB per file); design.md's 26 GB assumed about 13 sectors per star.

design.md puts the blind test before the hunt ("First prove the method on a blind test"). The test missed 3 of 5 targets. **The hunt has not been run, and waits for the owner's decision (R58).** This report makes no recommendation on it.

**Directions the failures point to, if the method is revised:**
- Give `size` and `secondary` a flag-only mode where a strong signal's fit or dip is ambiguous: grazing fits, and an equal-depth dip at phase 0.5, which can mean the true period is half the candidate's.
- Stop the `size` fit from running to grazing orbits on strong transits.
- Handle a sibling's transit as a known dip in `secondary`.
- Match epochs for periodic candidates on the best-fit period, not only the first two transit times (scorer, TOI-7510.01).
- Treat skipped checks as lower confidence than a pass.

Judging any revision needs a **fresh held-out test set**. This set was run and scored once and is spent: any change made now would have been seen against it. Thresholds in `config.TH` are unchanged since `ae9fd3a`.

## Changes after the blind test

The final code review, after the blind test, found these defects. No threshold changed.

- **Corrupt sectors (changes vetting; ruling R61).** A sector whose median good PDCSAP flux is zero or negative is now skipped, with the reason kept in the star's metadata, and cadences with a non-positive flux error no longer count as good. Before, such a sector was divided by its negative median and kept, so every transit became a bump; the search dropped those cadences, but vetting used them. Of the 385 stars prepared for calibration and test, one sector was affected: sector 50 of TIC 162689341 (TOI-1838.01). With it skipped, TOI-1838.01 goes from fail to flag, so recovery at expected SNR >= 15 would be 39/47 = 0.830, still below the 0.90 goal. The defect was found by examining this test-set failure, so the change is test-informed: the fixed code has no clean blind test, and measuring it needs a fresh held-out set. The scored numbers in this report describe `ae9fd3a`.
- **Novelty labels (labels only).** Known objects were labelled NEW or NEW-BUT-TCE-EXISTS in four ways: a candidate found at two or three times a catalog period was compared only with every second or third catalog transit counted from the catalog epoch, so it was missed when its transits fell on the other cycles; catalog ephemerides that had drifted within their own timing errors no longer matched; periodic candidates were never matched event by event; and the duration check rejected matches whose timing was right. Novelty now matches on the catalog's own cycle grid, widens the timing tolerance by three times the catalog's timing uncertainty (capped at 0.1 P), matches periodic candidates event by event, and waives the duration check for a candidate at the catalog period whose every event lies within that tolerance (ruling R62). Relabelling the stored runs with the fixed code moves 10 of the 34 non-fail NEW or NEW-BUT-TCE-EXISTS candidates to a known label (6 in calibration, 4 in the test set, among them the confirmed planet TOI-5803.01, found at three times its period), with no other label change. Novelty is not scored, so no number in this report changes.

## Sources

- Blind test: `data/runs/test-20261224/` (`report.md`, `run.json`, `timing.csv`, `checks.jsonl`, `candidates.jsonl`, `inverted/`); run log start 04:01:25, end 04:48:31.
- Calibration (verification, same commit and thresholds): `data/runs/calib-verify-20261224/`, `data/runs/inject-verify-20261224/` (`report.md`, `injections.csv`).
- Tuning: `data/tuning/20261224-094955/` (`chosen.json`, `grid.csv`); the tuning notes, and rulings R47, R48, R49, R51, R57 and R58 in the project ledger.
- Computed here: runtime statistics from `timing.csv`; exact intervals and the Fisher test from the counts above; the period split and the injection counts by transit number from the report tables and `injections.csv`.
- Changes after the blind test: novelty labels of the stored runs and the checks of TIC 162689341 recomputed offline with the fixed code (no new search), as recorded in the project ledger.
