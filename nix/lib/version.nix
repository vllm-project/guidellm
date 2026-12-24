# Cargo.toml holds the next release (x.y.z). The release commit sets
# tag-rev-count to its own commit count; every later commit is a dev build.
# If anything needed for that is missing, the Cargo.toml version is used as is.
{ cargo, revCount }:
let
  raw = cargo.workspace.package.version;
  match = builtins.match "([0-9]+\\.[0-9]+\\.[0-9]+).*" raw;
  tagRevCount = cargo.workspace.metadata.guidellm.tag-rev-count or null;
  known = revCount != null && tagRevCount != null && match != null && revCount >= tagRevCount;
  base = builtins.head match;
  n = revCount - tagRevCount;
  cargoVersion =
    if !known then raw
    else if n == 0 then base
    else "${base}-dev.${toString n}";
in
{
  inherit cargoVersion;
  # PEP 440 spelling for Nix
  version = builtins.replaceStrings [ "-dev." ] [ ".dev" ] cargoVersion;
}
