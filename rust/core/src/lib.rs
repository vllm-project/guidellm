//! Core `GuideLLM` functionality, independent of Python.

/// Return a greeting from `GuideLLM`'s Rust core.
#[must_use]
pub const fn hello_world() -> &'static str {
    "Hello from GuideLLM Rust!"
}
