{ inputs, ... }:
{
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
