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
- [docs/blindtest-report.md](docs/blindtest-report.md): the blind test result and the known limits.

## Usage

Needs Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and a Rust toolchain. `uv sync` installs the package and builds the Rust extension in release mode, and rebuilds it when the Rust sources change. The `hunt` command refuses to run on a debug build of the extension.

Data goes under `data/` in the repository, or under the folder named by the `EXO_DATA` environment variable.

The stages run in this order:

```sh
uv run hunt catalogs              # today's catalog snapshot (TOI, CTOI, confirmed planets) and the SPOC TCE tables
uv run hunt hunt select           # draw 1,000 stars with 10+ sectors and Tmag <= 13; prints the download estimate
uv run hunt hunt run              # download, prepare, search, check and label every sector of each star
uv run hunt review RUN            # build the review pages: candidates labelled NEW or NEW-BUT-TCE-EXISTS that do not fail
uv run hunt serve RUN             # review them at http://127.0.0.1:8765/; decisions go to RUN/decisions.json
uv run hunt review RUN --dossiers-only   # write an evidence dossier for each candidate marked keep
```

`hunt hunt select` takes `--min-sectors`, `--max-tmag`, `--limit` and `--seed`. RUN is a run id (a folder under `runs/` in the data folder) or the path of a run folder; `hunt hunt run` prints it. A plain `hunt review RUN` rebuilds the pages and also writes the dossiers.

**Resuming.** `hunt hunt run` works 25 stars at a time and saves each star as soon as it is done, so it can be stopped at any point, Ctrl-C included. Run it again and it resumes the newest hunt run that still has stars to do (stars never run, and stars that errored), or starts a new run when none has. `--run-id ID` resumes (or starts) a named run instead, and `--new` starts a fresh run even when an unfinished one exists. It prints the run folder first, then one line per star. A run keeps its own copy of the targets, so a later `hunt hunt select` does not change a run already started. A star whose download fails for good (HTTP 4xx other than 408 and 429) is recorded as that star's error; any other download failure stops the run, and the next run retries it.

**Disk.** 1,000 stars download about 39 GB of light curves (a mean of 20 sectors at about 2 MB each). The raw files are kept, and the prepared light curves add about 37% of that, roughly 14 GB more. `hunt hunt run` checks the free space before it downloads and stops if it is short.

## Note on reporting

ExoFOP only accepts community candidates that have been published in refereed literature. Candidates from this project are written up as standalone evidence reports.
