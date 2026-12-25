"""Wall time and peak RSS of engine.single_box_search with durations(3.5), at 1 and 8 threads.

Usage: uv run python bench/bench_single.py
Each case runs in its own subprocess, so RAYON_NUM_THREADS and peak RSS are per case.
Wall time is the best of 3 calls.
"""
import os
import resource
import subprocess
import sys
import time

import numpy as np

from exoplanets import _core, config, engine

CADENCE = 2 / 1440


def star(n_sectors):
    """CVZ-like star: 13 consecutive sectors (27.4 d apart) every other year, white noise.

    Each sector holds 26.4 d of 2-min cadences minus a 1 d orbit gap: 18,288 points.
    """
    t = []
    for s in range(n_sectors):
        start = 730.5 * (s // 13) + 27.4 * (s % 13)
        ts = start + np.arange(0, 26.4, CADENCE)
        t.append(ts[np.abs(ts - start - 13.2) > 0.5])
    t = 1500.0 + np.concatenate(t)
    r = 1e-3 * np.random.default_rng(0).standard_normal(t.size)
    return t, r, np.full(t.size, 1e6)


def run_case(n_sectors):
    t, r, ivar = star(n_sectors)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        engine.single_box_search(t, r, ivar, config.durations(3.5), CADENCE, 10)
        times.append(time.perf_counter() - start)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    print(t.size, f"{t[-1] - t[0]:.0f}", min(times), peak)


def main():
    if _core.build_info()["debug"]:
        sys.exit("refusing to benchmark a debug build of exoplanets._core")
    print(f"{'points':>8} {'span d':>7} {'threads':>7} {'wall s':>8} {'peak RSS MB':>11}")
    for n_sectors in (1, 37):
        for threads in (1, 8):
            env = os.environ | {"RAYON_NUM_THREADS": str(threads)}
            out = subprocess.run([sys.executable, __file__, str(n_sectors)], env=env,
                                 capture_output=True, text=True, check=True)
            n, span, wall, peak = out.stdout.split()
            print(f"{n:>8} {span:>7} {threads:>7} {float(wall):>8.3f} {float(peak):>11.0f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_case(int(sys.argv[1]))
    else:
        main()
