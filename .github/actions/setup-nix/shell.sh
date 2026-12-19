#!/usr/bin/env bash
set -euo pipefail

# GitHub does not expand expressions or environment variables in custom shells.
# setup-nix selects the installable before workflow commands use this wrapper.
exec nix develop --no-write-lock-file "${NIX_DEVSHELL:?Run setup-nix first}" \
    --command bash -euo pipefail "$@"
