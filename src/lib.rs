use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod kernels;

/// Largest t0 grid accepted; a 5-year span at 2-min steps is ~1.3M.
const MAX_T0: f64 = 1e8;

/// Largest BLS phase grid accepted, in bins per period; the pipeline's is 40 d / (0.04 d / 10) = 10,000.
const MAX_BINS: f64 = 1e6;

fn require(ok: bool, msg: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(msg.to_owned()))
    }
}

#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("debug", cfg!(debug_assertions))?;
    d.set_item("version", env!("CARGO_PKG_VERSION"))?;
    Ok(d)
}

/// Best box per t0 over durations; same keys and definitions as refsearch.single_box_reference.
#[pyfunction]
fn single_box_search<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    r: PyReadonlyArray1<'py, f64>,
    ivar: PyReadonlyArray1<'py, f64>,
    durations: PyReadonlyArray1<'py, f64>,
    t0_step: f64,
    min_points: i64,
) -> PyResult<Bound<'py, PyDict>> {
    // Owned copies accept any strides and keep Python-owned memory out of the GIL-free section.
    let [t, r, ivar, durations] = [t, r, ivar, durations].map(|x| x.as_array().to_vec());
    require(!t.is_empty(), "t must not be empty")?;
    require(r.len() == t.len() && ivar.len() == t.len(), "t, r and ivar must have the same length")?;
    for (name, x) in [("t", &t), ("r", &r), ("ivar", &ivar)] {
        require(x.iter().all(|v| v.is_finite()), &format!("{name} must be finite"))?;
    }
    require(ivar.iter().all(|&v| v > 0.0), "ivar must be positive")?;
    require(t.windows(2).all(|w| w[0] <= w[1]), "t must be sorted ascending")?;
    require(
        !durations.is_empty() && durations.iter().all(|&d| d.is_finite() && d > 0.0),
        "durations must be non-empty, finite and positive",
    )?;
    require(t0_step.is_finite() && t0_step > 0.0, "t0_step must be finite and positive")?;
    require(min_points >= 1, "min_points must be at least 1")?;
    require((t[t.len() - 1] - t[0]) / t0_step < MAX_T0, "t0 grid over 1e8 points: check t0_step")?;

    let out = py.detach(|| kernels::single::search(&t, &r, &ivar, &durations, t0_step, min_points as usize));
    let d = PyDict::new(py);
    for (k, v) in [
        ("t0", out.t0),
        ("depth", out.depth),
        ("snr_white", out.snr_white),
        ("snr_d", out.snr_d),
        ("duration", out.duration),
        ("n_in", out.n_in),
        ("sigma_d", out.sigma_d),
    ] {
        d.set_item(k, v.into_pyarray(py))?;
    }
    Ok(d)
}

/// BLS periodogram, one value per period: astropy's `BoxLeastSquares(t, y, dy=ivar**-0.5).power(periods,
/// durations, objective="likelihood", method="fast", oversample=oversample)`. t need not be sorted.
#[pyfunction]
fn bls<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    ivar: PyReadonlyArray1<'py, f64>,
    periods: PyReadonlyArray1<'py, f64>,
    durations: PyReadonlyArray1<'py, f64>,
    oversample: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let [t, y, ivar, periods, durations] = [t, y, ivar, periods, durations].map(|x| x.as_array().to_vec());
    require(!t.is_empty(), "t must not be empty")?;
    require(y.len() == t.len() && ivar.len() == t.len(), "t, y and ivar must have the same length")?;
    for (name, x) in [("t", &t), ("y", &y), ("ivar", &ivar)] {
        require(x.iter().all(|v| v.is_finite()), &format!("{name} must be finite"))?;
    }
    require(ivar.iter().all(|&v| v > 0.0), "ivar must be positive")?;
    for (name, x) in [("periods", &periods), ("durations", &durations)] {
        let ok = !x.is_empty() && x.iter().all(|&v| v.is_finite() && v > 0.0);
        require(ok, &format!("{name} must be non-empty, finite and positive"))?;
    }
    require(oversample >= 1, "oversample must be at least 1")?;
    let min = |x: &[f64]| x.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |x: &[f64]| x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    require(max(&durations) < min(&periods), "max(durations) must be less than min(periods), as in astropy")?;
    require(
        max(&periods) / (min(&durations) / oversample as f64) < MAX_BINS,
        "phase grid over 1e6 bins: check periods, durations and oversample",
    )?;

    let out = py.detach(|| kernels::bls::periodogram(&t, &y, &ivar, &periods, &durations, oversample as usize));
    let d = PyDict::new(py);
    for (k, v) in [
        ("power", out.power),
        ("depth", out.depth),
        ("depth_err", out.depth_err),
        ("duration", out.duration),
        ("transit_time", out.transit_time),
        ("depth_snr", out.depth_snr),
        ("log_likelihood", out.log_likelihood),
    ] {
        d.set_item(k, v.into_pyarray(py))?;
    }
    Ok(d)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(single_box_search, m)?)?;
    m.add_function(wrap_pyfunction!(bls, m)?)?;
    Ok(())
}
