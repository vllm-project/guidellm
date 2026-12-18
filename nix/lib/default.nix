{ inputs, ... }:
{
  # Create packaged versions of GuideLLM for all available Python interpreters
  mkGuidellmVariants =
    {
      pkgs,
      package,
      workspace,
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
        name = "guidellm-python${pkgs.lib.replaceStrings [ "." ] [ "" ] python.pythonVersion}";
        value = package.override { inherit python workspace; };
      }) availableInterpreters
    );
}
