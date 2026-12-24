{ inputs, ... }:
{
  # Derive the package version from Cargo.toml and the commit count
  packageVersion = import ./version.nix;

  # Return the default uv workspace
  defaultUvWorkspace = inputs.uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ../..; };

  # Return the default python interpreter (read from .python-version)
  defaultPython =
    pkgs:
    let
      version = pkgs.lib.trim (builtins.readFile ../../.python-version);
      attr = "python" + pkgs.lib.replaceStrings [ "." ] [ "" ] (pkgs.lib.versions.majorMinor version);
    in
    pkgs.${attr} or (throw "No nixpkgs interpreter for Python ${version}");

  # Generate a set of Python variants for the given package
  mkPythonVariants =
    {
      pkgs,
      workspace,
      mkVariant,
      prefix ? "",
    }:
    let
      interpreters = inputs.pyproject-nix.lib.util.filterPythonInterpreters {
        inherit (workspace) requires-python;
        inherit (pkgs) pythonInterpreters;
      };
      availableInterpreters = builtins.filter (
        python: pkgs.lib.meta.availableOn pkgs.stdenv.hostPlatform python
      ) interpreters;
    in
    pkgs.lib.listToAttrs (
      map (python: {
        name = "${prefix}python${pkgs.lib.replaceStrings [ "." ] [ "" ] python.pythonVersion}";
        value = mkVariant python;
      }) availableInterpreters
    );
}
