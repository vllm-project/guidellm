"""Type stubs for the guidellm._rust extension built by the connector crate."""

def hello_world() -> str:
    """Return a greeting from the Rust core.

    :returns: The GuideLLM greeting string.
    """

def version_info() -> dict[str, str]:
    """Return the Cargo package version and compatibility metadata.

    :returns: The SemVer version and legacy Git fields set to "unknown".
    """
