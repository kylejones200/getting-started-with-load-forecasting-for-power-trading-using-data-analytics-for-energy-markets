use getting_started_with_load_forecasting_for_power_trading_using_data_analytics_for_energy_markets_core::{apply_weather_impact, generate_base_load_curve};
use numpy::{PyArray1, PyReadonlyArray1, IntoPyArray};
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (hours, base_load, seed=42))]
fn generate_base_load_curve_py<'py>(py: Python<'py>, hours: usize, base_load: f64, seed: u64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(generate_base_load_curve(hours, base_load, seed).into_pyarray(py))
}

#[pyfunction]
fn apply_weather_impact_py<'py>(py: Python<'py>, load: PyReadonlyArray1<f64>, temp: f64, humidity: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(apply_weather_impact(load.as_slice()?, temp, humidity).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (hours=168, base_load=1000.0, seed=42, iterations=5_000))]
fn bench_kernel_py(hours: usize, base_load: f64, seed: u64, iterations: usize) -> PyResult<f64> {
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let l = generate_base_load_curve(hours, base_load, seed);
        let _ = apply_weather_impact(&l, 82.0, 65.0);
    }
    Ok(start.elapsed().as_secs_f64())
}

#[pymodule]
fn getting_started_with_load_forecasting_for_power_trading_using_data_analytics_for_energy_markets_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(generate_base_load_curve_py, m)?)?;
    m.add_function(wrap_pyfunction!(apply_weather_impact_py, m)?)?;
    m.add_function(wrap_pyfunction!(bench_kernel_py, m)?)?;
    Ok(())
}
