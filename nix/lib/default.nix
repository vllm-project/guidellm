{ inputs, ... }:
let
  # Import uv workspace to access attributes
  workspace = inputs.uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ../..; };
in
rec {
  # Create a packaged version of GuideLLM for a specific Python interpreter
  mkGuidellm =
    { pkgs, python }:
    import ../packages/guidellm.nix {
      inherit
        inputs
        pkgs
        python
        workspace
        ;
    };

  # Create packaged versions of GuideLLM for all available Python interpreters
  mkAllGuidellm =
    pkgs:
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
        value = mkGuidellm { inherit pkgs python; };
      }) availableInterpreters
    );
}
