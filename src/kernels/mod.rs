// Compute kernels: pure Rust on slices, no Python types (src/lib.rs does the conversion).
pub mod bls;
pub mod single;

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
