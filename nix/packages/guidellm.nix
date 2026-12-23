{
  inputs,
  flake,
  pkgs,
  python ? flake.lib.defaultPython pkgs,
  workspace ? flake.lib.defaultUvWorkspace,
}:
let
  rust = pkgs.rust-bin.fromRustupToolchainFile ../../rust-toolchain.toml;
  rustPlatform = pkgs.makeRustPlatform {
    cargo = rust;
    rustc = rust;
  };
  buildTools = [
    pkgs.pkg-config
    rust
  ]
  ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.patchelf ];
  runtimePrograms = [ pkgs.ffmpeg-headless ];
  runtimeLibraries =
    runtimePrograms
    ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
    ];
  version =
    let
      # uv2nix can't read dynamic versions, so read it from Cargo.toml
      cargoVersion = (pkgs.lib.importTOML ../../Cargo.toml).workspace.package.version;
      # Convert to the PEP 440 spelling
      pep440Version = builtins.replaceStrings [ "-dev." ] [ ".dev" ] cargoVersion;
      parsedVersion = inputs.pyproject-nix.lib.pep440.parseVersion pep440Version;
    in
      builtins.deepSeq parsedVersion parsedVersion.str;
  pythonSet =
    (pkgs.callPackage inputs.pyproject-nix.build.packages {
      inherit python;
    }).overrideScope
      (
        pkgs.lib.composeManyExtensions [
          inputs.pyproject-build-systems.overlays.wheel
          # The workspace's locked build backends take precedence over the defaults
          (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
          (_final: prev: {
            guidellm = prev.guidellm.overrideAttrs (old: {
              # Patch the version because uv2nix cannot read dynamic versions
              inherit version;
              __intentionallyOverridingVersion = true;
              name = "${old.pname}-${version}";
              outputs = [
                "out"
                "dist"
              ];
              # Build an sdist alongside the wheel already requested by the build hook
              uvBuildFlags = (old.uvBuildFlags or [ ]) ++ [ "--sdist" ];
              nativeBuildInputs =
                (old.nativeBuildInputs or [ ])
                ++ buildTools
                ++ [
                  rustPlatform.cargoSetupHook
                ]
                ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.autoPatchelfHook ];
              # Patch the installed extension for Nix
              buildInputs =
                (old.buildInputs or [ ])
                ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
                  pkgs.stdenv.cc.cc.lib
                ];
              # Maturin's PEP 517 frontend defaults to native wheels unless explicit
              env = (old.env or { }) // {
                MATURIN_PEP517_ARGS = "--compatibility pypi";
                # Let Maturin audit system-library dependencies without store RPATHs
                NIX_DONT_SET_RPATH = "1";
                NIX_NO_SELF_RPATH = "1";
              };
              # The Nix Python platform override bypasses wheel auditing
              preBuild = (old.preBuild or "") + ''
                unset _PYTHON_HOST_PLATFORM
              '';
              # Vendor the workspace dependencies for sandboxed builds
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
      # Let consumers reuse various inputs
      packageEnv = {
        inherit
          pkgs
          workspace
          rust
          python
          ;
      };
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
