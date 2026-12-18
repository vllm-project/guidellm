{
  description = "Tooling and Environments for GuideLLM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs?ref=nixos-unstable";
    blueprint.url = "github:numtide/blueprint";
    blueprint.inputs.nixpkgs.follows = "nixpkgs";

    pyproject-nix.url = "github:pyproject-nix/pyproject.nix";
    pyproject-nix.inputs.nixpkgs.follows = "nixpkgs";

    uv2nix.url = "github:pyproject-nix/uv2nix";
    uv2nix.inputs.nixpkgs.follows = "nixpkgs";
    uv2nix.inputs.pyproject-nix.follows = "pyproject-nix";

    pyproject-build-systems.url = "github:pyproject-nix/build-system-pkgs";
    pyproject-build-systems.inputs.nixpkgs.follows = "nixpkgs";
    pyproject-build-systems.inputs.pyproject-nix.follows = "pyproject-nix";
    pyproject-build-systems.inputs.uv2nix.follows = "uv2nix";

    rust-overlay.url = "github:oxalica/rust-overlay";
    rust-overlay.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    inputs:
    let
      blueprint = inputs.blueprint {
        inherit inputs;
        systems = [
          "aarch64-linux"
          "x86_64-linux"
          "aarch64-darwin"
        ];
        prefix = "nix/";

        nixpkgs.overlays = [
          inputs.rust-overlay.overlays.default
        ];
      };
    in
    blueprint
    // {
      # Expose discovered Python variants alongside Blueprint's default package
      packages = builtins.mapAttrs (
        _system: packages:
        packages
        // blueprint.lib.mkPythonVariants {
          prefix = "guidellm-";
          mkVariant =
            python:
            packages.guidellm.override {
              inherit python;
              inherit (packages.guidellm) workspace;
            };
          inherit (packages.guidellm) pkgs workspace;
        }
      ) blueprint.packages;

      devShells = builtins.mapAttrs (
        system: shells:
        shells
        // blueprint.lib.mkPythonVariants {
          inherit (blueprint.packages.${system}.guidellm) pkgs workspace;
          mkVariant =
            python:
            shells.default.override {
              inherit python;
              isVariant = true;
            };
        }
      ) blueprint.devShells;
    };
}
