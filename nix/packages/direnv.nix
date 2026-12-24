# Passthru of the direnv package from nixpkgs.
# This is used in CI to avoid installing direnv separately.
{ pkgs, ... }:
pkgs.direnv
