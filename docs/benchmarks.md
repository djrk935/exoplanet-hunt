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
