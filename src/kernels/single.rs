//! Single-transit box search: the best box per t0 over a set of durations.
//! A port of `exoplanets.refsearch.single_box_reference`, which defines every value. The t0 grid,
//! the window edges and the medians use the reference's own f64 expressions, so they match it bit
//! for bit; the window sums match it to rounding.

use rayon::prelude::*;
use std::ops::Range;

/// Per-t0 values of the best duration (NaN where no duration is valid), plus σ_D per duration.
pub struct SingleBox {
    pub t0: Vec<f64>,
    pub depth: Vec<f64>,
    pub snr_white: Vec<f64>,
    pub snr_d: Vec<f64>,
    pub duration: Vec<f64>,
    pub n_in: Vec<f64>,
    pub sigma_d: Vec<f64>,
}

/// t0 values per parallel task. Fixed, so the output never depends on the thread count.
const CHUNK: usize = 512;

/// Neumaier-compensated prefix sums: the sum of x[..k] is s[k] + c[k].
struct Prefix {
    s: Vec<f64>,
    c: Vec<f64>,
}

impl Prefix {
    fn new(x: impl ExactSizeIterator<Item = f64>) -> Self {
        let (mut s, mut c) = (Vec::with_capacity(x.len() + 1), Vec::with_capacity(x.len() + 1));
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        s.push(sum);
        c.push(comp);
        for v in x {
            let next = sum + v;
            comp += if sum.abs() >= v.abs() { (sum - next) + v } else { (v - next) + sum };
            sum = next;
            s.push(sum);
            c.push(comp);
        }
        Prefix { s, c }
    }

    /// Sum of x[i..j]. The compensation terms restore the digits that S[j] - S[i] cancels.
    fn window(&self, i: usize, j: usize) -> f64 {
        (self.s[j] - self.s[i]) + (self.c[j] - self.c[i])
    }
}

struct Sweep<'a> {
    t: &'a [f64],
    a: Prefix, // ivar * r
    b: Prefix, // ivar
    t0_step: f64,
    min_points: usize,
}

impl Sweep<'_> {
    fn t0(&self, k: usize) -> f64 {
        self.t[0] + k as f64 * self.t0_step
    }

    /// Calls f(k, n, a, b) for each t0 index k in ks whose window t0 - D/2 <= t < t0 + D/2 holds
    /// n >= min_points cadences, with a = sum of ivar * r and b = sum of ivar over the window.
    fn windows(&self, dur: f64, ks: Range<usize>, mut f: impl FnMut(usize, f64, f64, f64)) {
        let t = self.t;
        let edges = |k| (self.t0(k) - 0.5 * dur, self.t0(k) + 0.5 * dur);
        let (lo, hi) = edges(ks.start);
        let (mut i, mut j) = (t.partition_point(|&x| x < lo), t.partition_point(|&x| x < hi));
        for k in ks {
            let (lo, hi) = edges(k);
            while i < t.len() && t[i] < lo {
                i += 1;
            }
            while j < t.len() && t[j] < hi {
                j += 1;
            }
            if j - i >= self.min_points {
                f(k, (j - i) as f64, self.a.window(i, j), self.b.window(i, j));
            }
        }
    }
}

/// numpy's median: the middle value, or the mean of the two middle values. x is reordered.
fn median(x: &mut [f64]) -> f64 {
    let n = x.len();
    let (low, &mut mid, _) = x.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        mid
    } else {
        (low.iter().copied().fold(f64::NEG_INFINITY, f64::max) + mid) / 2.0
    }
}

#[derive(Clone, Copy)]
struct Best {
    snr: f64,
    depth: f64,
    white: f64,
    n: f64,
    dur: f64,
}

impl Best {
    const NONE: Best = Best { snr: f64::NAN, depth: f64::NAN, white: f64::NAN, n: f64::NAN, dur: f64::NAN };
}

/// Best box per t0 over `durations`, by snr_d; ties go to the lowest duration index.
/// Expects validated input: t non-empty and sorted ascending, t, r and ivar finite and of equal
/// length, ivar > 0, durations and t0_step finite and positive, min_points >= 1.
pub fn search(t: &[f64], r: &[f64], ivar: &[f64], durations: &[f64], t0_step: f64, min_points: usize) -> SingleBox {
    let sweep = Sweep {
        t,
        a: Prefix::new(r.iter().zip(ivar).map(|(r, w)| w * r)),
        b: Prefix::new(ivar.iter().copied()),
        t0_step,
        min_points,
    };
    let nk = ((t[t.len() - 1] - t[0]) / t0_step).floor() as usize + 1;

    // σ_D = 1.4826 * MAD of the depths over the valid t0 values; NaN if there are none.
    let sigma_d: Vec<f64> = durations
        .par_iter()
        .map(|&dur| {
            // One exact allocation: growing it leaves every size class resident (680k points: 2.5x peak RSS on macOS).
            let mut dep = Vec::with_capacity(nk);
            sweep.windows(dur, 0..nk, |_, _, a, b| dep.push(-a / b));
            if dep.is_empty() {
                return f64::NAN;
            }
            let med = median(&mut dep);
            dep.iter_mut().for_each(|x| *x = (*x - med).abs());
            1.4826 * median(&mut dep)
        })
        .collect();

    // Each t0 scans the durations in order and keeps a strictly higher snr_d: ties go to the lowest index.
    let mut best = vec![Best::NONE; nk];
    best.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
        let k0 = c * CHUNK;
        for (&dur, &sigma) in durations.iter().zip(&sigma_d) {
            if !(sigma.is_finite() && sigma > 0.0) {
                continue; // snr_d is NaN for every t0
            }
            sweep.windows(dur, k0..k0 + out.len(), |k, n, a, b| {
                let depth = -a / b;
                let snr = depth / sigma;
                let o = &mut out[k - k0];
                if o.snr.is_nan() || snr > o.snr {
                    *o = Best { snr, depth, white: depth * b.sqrt(), n, dur };
                }
            });
        }
    });

    SingleBox {
        t0: (0..nk).map(|k| sweep.t0(k)).collect(),
        depth: best.iter().map(|o| o.depth).collect(),
        snr_white: best.iter().map(|o| o.white).collect(),
        snr_d: best.iter().map(|o| o.snr).collect(),
        duration: best.iter().map(|o| o.dur).collect(),
        n_in: best.iter().map(|o| o.n).collect(),
        sigma_d,
    }
}
