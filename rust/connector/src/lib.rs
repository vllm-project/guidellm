//! Python bindings for `GuideLLM`'s Rust libraries.

use pyo3::prelude::*;

#[pyfunction]
const fn hello_world() -> &'static str {
    guidellm_core::hello_world()
}

#[pymodule(name = "_rust")]
fn guidellm_connector(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hello_world, m)?)?;
    Ok(())
}
