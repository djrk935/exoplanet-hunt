"""Wall time and peak RSS of BLS over the full Ofir grid on ~110k points: engine.bls at 1 and 8 threads, and astropy.

Usage: uv run python bench/bench_bls.py
Each case runs in its own subprocess, so RAYON_NUM_THREADS and peak RSS are per case.
Wall time is the best of 3 calls.
"""
import os
import resource
import subprocess
import sys
import time

from astropy.timeseries import BoxLeastSquares
from transitleastsquares.grid import period_grid

from bench_single import star
from exoplanets import _core, config, engine

N_SECTORS = 6  # 109,728 points over 163 d


def run_case(impl):
    t, r, ivar = star(N_SECTORS)
    y = 1.0 + r  # a flat light curve near 1.0, like the pipeline's flat[1.0]
    span = t[-1] - t[0]
    periods = period_grid(R_star=1, M_star=1, time_span=span, period_min=0.5, period_max=min(span / 2, 40),
                          oversampling_factor=3)
    durations = config.durations(1.0)
    if impl == "astropy":
        call = lambda: BoxLeastSquares(t, y, ivar**-0.5).power(periods, durations, objective="likelihood",
                                                                 method="fast", oversample=10)
    else:
        call = lambda: engine.bls(t, y, ivar, periods, durations, 10)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    print(t.size, periods.size, min(times), peak)


def main():
    print(f"{'points':>8} {'periods':>7} {'impl':>8} {'threads':>7} {'wall s':>8} {'peak RSS MB':>11}")
    for impl, threads in (("rust", 1), ("rust", 8), ("astropy", 1)):
        env = os.environ | {"RAYON_NUM_THREADS": str(threads)}
        out = subprocess.run([sys.executable, __file__, impl], env=env, capture_output=True, text=True, check=True)
        n, n_periods, wall, peak = out.stdout.split()
        print(f"{n:>8} {n_periods:>7} {impl:>8} {threads:>7} {float(wall):>8.3f} {float(peak):>11.0f}")


if __name__ == "__main__":
    if _core.build_info()["debug"]:
        sys.exit("refusing to benchmark a debug build of exoplanets._core")
    if len(sys.argv) > 1:
        run_case(sys.argv[1])
    else:
        main()
