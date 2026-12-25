# Benchmarks

Machine: Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, macOS (Darwin 27.0). Rust 1.100 release build (`lto = "fat"`, `codegen-units = 1`); `_core.build_info()["debug"]` is `False`.

## single_box_search

`uv run python bench/bench_single.py` (2026-12-22). It calls `engine.single_box_search` with `durations(3.5)` (36 durations, 0.04 to 1.12 d), `t0_step = 2/1440` and `min_points = 10`. Each case runs in its own subprocess with `RAYON_NUM_THREADS` set. Wall time is the best of 3 calls. Peak RSS is for the whole process, including the interpreter and the inputs (an idle interpreter with numpy and `exoplanets` loaded uses ~27 MB).

- 18,288 points: one sector, 26.4 d of 2-min cadences minus a 1 d orbit gap.
- 676,656 points: 37 such sectors, 13 consecutive sectors every other year. They span 1,761 d, so the grid has 1,268,208 t0 values.

| Machine | Points | Threads | Wall time | Peak RSS |
|---|---:|---:|---:|---:|
| M1 Pro | 18,288 | 1 | 0.008 s | 39 MB |
| M1 Pro | 18,288 | 8 | 0.003 s | 40 MB |
| M1 Pro | 676,656 | 1 | 0.355 s | 214 MB |
| M1 Pro | 676,656 | 8 | 0.071 s | 236 MB |

Both limits are met. The target was under 0.5 s for 18k points on 8 threads, and the memory bound was under ~1 GB at 680k points.

## bls

`uv run python bench/bench_bls.py` (2026-12-22). It runs `engine.bls` at 1 and 8 threads, and astropy 8.0.3's `BoxLeastSquares(t, y, dy).power(..., objective="likelihood", method="fast", oversample=10)`. The astropy wheel is single-threaded: it is built without OpenMP. Each case runs in its own subprocess with `RAYON_NUM_THREADS` set. Wall time is the best of 3 calls. Peak RSS is for the whole process; the interpreter with astropy, transitleastsquares and the inputs loaded already uses ~145 MB.

- 109,728 points: 6 consecutive sectors like the ones above, spanning 163 d. y is 1 plus white noise, like the pipeline's `flat[1.0]`.
- Periods: the full Ofir grid, `period_grid(R_star=1, M_star=1, time_span=163.4, period_min=0.5, period_max=40, oversampling_factor=3)`. That is 17,352 periods from 0.60 to 39.99 d.
- Durations: `durations(1.0)` (23 durations, 0.04 to 0.33 d), `oversample=10`.

| Machine | Points | Periods | Implementation | Threads | Wall time | Peak RSS |
|---|---:|---:|---|---:|---:|---:|
| M1 Pro | 109,728 | 17,352 | Rust `engine.bls` | 1 | 4.090 s | 154 MB |
| M1 Pro | 109,728 | 17,352 | Rust `engine.bls` | 8 | 0.675 s | 163 MB |
| M1 Pro | 109,728 | 17,352 | astropy `method="fast"` | 1 | 9.662 s | 149 MB |

A second run gave 4.008 s, 0.755 s and 9.331 s. On 8 threads Rust is about 13x faster than astropy, and on 1 thread about 2.3x. Fed the ivar that astropy derives from dy, all 7 outputs on this data match astropy's bit for bit at all 17,352 periods (checked once; `tests/test_engine_bls.py` holds parity to rtol 1e-8, and to the bit on macOS arm64).
