{
  inputs,
  pkgs,
  python ? pkgs.python313,
  workspace ? inputs.uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ../..; },
}:
let
  rust = pkgs.rust-bin.stable.latest.default;
  rustPlatform = pkgs.makeRustPlatform {
    cargo = rust;
    rustc = rust;
  };
  buildTools = [
    pkgs.git
    pkgs.pkg-config
    rust
  ];
  runtimePrograms = [ pkgs.ffmpeg-headless ];
  runtimeLibraries =
    runtimePrograms
    ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
    ];
  pythonSet =
    (pkgs.callPackage inputs.pyproject-nix.build.packages {
      inherit python;
    }).overrideScope
      (
        pkgs.lib.composeManyExtensions [
          inputs.pyproject-build-systems.overlays.wheel
          # The workspace's locked build backends take precedence over the defaults.
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          (_final: prev: {
            guidellm = prev.guidellm.overrideAttrs (old: {
              outputs = [
                "out"
                "dist"
              ];
              # Build an sdist alongside the wheel already requested by the build hook.
              uvBuildFlags = (old.uvBuildFlags or [ ]) ++ [ "--sdist" ];
              # The native wheel links against libraries in the Nix store.
              dontUsePyprojectInstallDistCheck = true;
              # setup.py probes Git and uses its existing fallback without a .git directory.
              nativeBuildInputs =
                (old.nativeBuildInputs or [ ])
                ++ buildTools
                ++ [
                  rustPlatform.cargoSetupHook
                ];
              # Vendor the workspace dependencies for sandboxed setuptools-rust builds.
              cargoDeps = rustPlatform.importCargoLock {
                lockFile = ../../Cargo.lock;
              };
              meta = (old.meta or { }) // {
                mainProgram = "guidellm";
              };
            });
          })
        ]
      );
  util = pkgs.callPackages inputs.pyproject-nix.build.util {
    python3 = python;
  };
in
(util.mkApplication {
  venv = pythonSet.mkVirtualEnv "guidellm-env" workspace.deps.default;
  package = pythonSet.guidellm;
}).overrideAttrs
  (old: {
    # mkApplication does not inherit the Python package's build inputs.
    nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ buildTools ++ [ pkgs.makeWrapper ];
    buildInputs = (old.buildInputs or [ ]) ++ runtimeLibraries;
    passthru = (old.passthru or { }) // {
      # Let variant generation reuse Blueprint's pkgs and this workspace.
      inherit pkgs workspace;
      # Preserve library outputs for the uv-managed development environment.
      inherit runtimeLibraries;
      dist = pythonSet.guidellm.dist;
    };

    # Make runtime programs available without relying on the caller's PATH.
    postFixup = (old.postFixup or "") + ''
      wrapProgram "$out/bin/guidellm" \
        --prefix PATH : "${pkgs.lib.makeBinPath runtimePrograms}"
    '';
  })
