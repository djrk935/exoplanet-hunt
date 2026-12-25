//! Box least squares periodogram: a port of astropy 8.0.3's `BoxLeastSquares(t, y, dy).power(periods,
//! durations, objective="likelihood", method="fast", oversample)`, that is core.py's shift of t and y
//! followed by bls.c's `run_bls`. Loop order and arithmetic follow the installed macOS arm64 wheel's
//! machine code: it has no OpenMP, and clang fused four multiply-adds, which `mul_add` reproduces. Ties
//! therefore resolve the same way, and every value matches that wheel's bit for bit.

use super::median;
use rayon::prelude::*;

/// One value per period. power is the objective, the log-likelihood. A period where no box has weight
/// both in and out of transit gets power = log_likelihood = -inf and NaN elsewhere (astropy returns
/// -inf power there and leaves its other outputs uninitialised).
pub struct Bls {
    pub power: Vec<f64>,
    pub depth: Vec<f64>,
    pub depth_err: Vec<f64>,
    pub duration: Vec<f64>,
    pub transit_time: Vec<f64>,
    pub depth_snr: Vec<f64>,
    pub log_likelihood: Vec<f64>,
}

/// The data as bls.c receives it from core.py, plus run_bls's per-call values.
struct Search<'a> {
    t: Vec<f64>, // t - t_ref, so run_bls's min_t is 0 and its `- min_t` and `+ min_t` are exact no-ops
    y: Vec<f64>, // y - median(y)
    ivar: &'a [f64],
    durations: &'a [f64],
    t_ref: f64,
    oversample: usize,
    bin_duration: f64,
    sum_y: f64,
    sum_ivar: f64,
}

/// The best box so far: its log-likelihood, depth, in- and out-of-transit weights, and first bin and
/// width in bins (as f64, so a period with no valid box gives NaN).
struct Best {
    ll: f64,
    depth: f64,
    ivar_in: f64,
    ivar_out: f64,
    n: f64,
    dur: f64,
}

impl Best {
    const NONE: Best = Best { ll: f64::NEG_INFINITY, depth: f64::NAN, ivar_in: f64::NAN, ivar_out: f64::NAN, n: f64::NAN, dur: f64::NAN };
}

impl Search<'_> {
    /// run_bls's loop body for one period; returns power, depth, depth_err, duration, transit_time, depth_snr.
    /// sy and si are scratch for the binned sums of ivar * y and ivar.
    fn period(&self, period: f64, sy: &mut Vec<f64>, si: &mut Vec<f64>) -> [f64; 6] {
        let (bd, os) = (self.bin_duration, self.oversample);
        let n_bins = (period / bd).ceil() as usize + os;
        sy.clear();
        sy.resize(n_bins + 1, 0.0);
        si.clear();
        si.resize(n_bins + 1, 0.0);
        // Sorted cadences fill a bin in runs, so each run is summed in registers: the same operations in the
        // same order as bls.c's sy[k] = fma(y, w, sy[k]), without waiting on a store per point (3x faster).
        let (mut cur, mut ay, mut aw) = (0, 0.0, 0.0); // bin 0 never holds data
        for ((&t, &y), &w) in self.t.iter().zip(&self.y).zip(self.ivar) {
            let k = ((-period).mul_add((t / period).floor(), t) / bd) as usize + 1;
            if k != cur {
                (sy[cur], si[cur]) = (ay, aw);
                (cur, ay, aw) = (k, sy[k], si[k]);
            }
            ay = y.mul_add(w, ay);
            aw += w;
        }
        (sy[cur], si[cur]) = (ay, aw);
        // Bins 1..=os overwrite the last os bins so boxes can wrap past phase 0. This discards the
        // partial last bin's sums, as bls.c does. Copied in bls.c's order, which matters if the ranges overlap.
        for n in 1..=os {
            sy[n_bins - os + n - 1] = sy[n];
            si[n_bins - os + n - 1] = si[n];
        }
        for n in 1..=n_bins {
            sy[n] += sy[n - 1];
            si[n] += si[n - 1];
        }

        // Durations outer, phases inner; only a strictly higher log-likelihood wins, so ties keep the first box.
        let mut best = Best::NONE;
        for &duration in self.durations {
            let dur = (duration / bd).round() as usize;
            for n in 0..(n_bins + 1).saturating_sub(dur) {
                let ivar_in = si[n + dur] - si[n];
                let ivar_out = self.sum_ivar - ivar_in;
                if ivar_in < f64::EPSILON || ivar_out < f64::EPSILON {
                    continue;
                }
                let wy_in = sy[n + dur] - sy[n];
                let y_in = wy_in / ivar_in;
                let y_out = (self.sum_y - wy_in) / ivar_out;
                let depth = y_out - y_in;
                let ll = 0.5 * ivar_in * depth * depth;
                if y_out >= y_in && ll > best.ll {
                    best = Best { ll, depth, ivar_in, ivar_out, n: n as f64, dur: dur as f64 };
                }
            }
        }

        // The values bls.c records at each new best, computed once for the last.
        let duration = best.dur * bd;
        let depth_err = (1.0 / best.ivar_in + 1.0 / best.ivar_out).sqrt();
        // bls.c's phase fmod(n * bin_duration + 0.5 * duration + min_t, period), then core.py adds t_ref
        let transit_time = best.n.mul_add(bd, 0.5 * duration) % period + self.t_ref;
        [best.ll, best.depth, depth_err, duration, transit_time, best.depth / depth_err]
    }
}

/// BLS over `periods`, each period's boxes scanned sequentially, so results do not depend on the
/// thread count. Expects validated input: t, y and ivar finite, non-empty and of equal length,
/// ivar > 0, periods and durations non-empty, finite and positive, max(durations) < min(periods),
/// oversample >= 1, and a phase grid small enough to allocate.
pub fn periodogram(t: &[f64], y: &[f64], ivar: &[f64], periods: &[f64], durations: &[f64], oversample: usize) -> Bls {
    // core.py
    let t_ref = t.iter().copied().fold(f64::INFINITY, f64::min);
    let med = median(&mut y.to_vec());
    let y: Vec<f64> = y.iter().map(|v| v - med).collect();
    // run_bls, before the period loop
    let (mut sum_y, mut sum_ivar) = (0.0, 0.0);
    for (&v, &w) in y.iter().zip(ivar) {
        sum_y = v.mul_add(w, sum_y);
        sum_ivar += w;
    }
    let min_duration = durations.iter().copied().fold(f64::INFINITY, f64::min);
    let search = Search {
        t: t.iter().map(|x| x - t_ref).collect(),
        y,
        ivar,
        durations,
        t_ref,
        oversample,
        bin_duration: min_duration / oversample as f64,
        sum_y,
        sum_ivar,
    };

    let rows: Vec<[f64; 6]> = periods
        .par_iter()
        .map_init(|| (Vec::new(), Vec::new()), |(sy, si), &p| search.period(p, sy, si))
        .collect();
    let col = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<f64>>();
    Bls {
        power: col(0),
        depth: col(1),
        depth_err: col(2),
        duration: col(3),
        transit_time: col(4),
        depth_snr: col(5),
        log_likelihood: col(0),
    }
}
