use pyo3::prelude::*;

mod encoding;
mod solver;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solver::solve, m)?)?;
    encoding::register(m)
}
