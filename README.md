# exoplanet-hunt

Hunting long-period exoplanets in public NASA TESS data.

NASA's automated planet search needs to see a planet cross its star at least twice. Planets on long orbits often show only **one or two dips** in the data, so they can slip through. This project searches multi-sector TESS 2-minute light curves for those single and paired dips. It then runs automated false-positive checks and puts each surviving candidate in front of a human reviewer.

## Approach

- **Python** handles data access, detrending, false-positive checks, plots and the review page: lightkurve, astropy, wotan, astroquery.
- **Rust** runs the search hot loop (a single-event box search and BLS) through PyO3 and maturin. It is held to numerical parity with numpy and astropy reference implementations.
- **Blind test first:** the pipeline must re-find known planets and reject labelled false positives, with its thresholds tuned on a separate calibration set, before it is trusted on unknown stars.

## Status

In development. The design and build plan are in `docs/`:

- [docs/research-brief.md](docs/research-brief.md): methods, false-positive traps and data strategy, with sources.
- [docs/design.md](docs/design.md): goals, architecture and the blind test.
- [docs/plans/2026-12-22-pipeline.md](docs/plans/2026-12-22-pipeline.md): the task-by-task build plan.

## Note on reporting

ExoFOP only accepts community candidates that have been published in refereed literature. Candidates from this project are written up as standalone evidence reports.
