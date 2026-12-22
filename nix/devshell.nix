{
  pkgs,
  perSystem,
  python ? null,
}:
let
  nativeLibraries = pkgs.lib.makeLibraryPath perSystem.self.default.runtimeLibraries;
  package = perSystem.self.default;
  packageEnv = package.packageEnv;
in
pkgs.mkShell {
  inputsFrom = [ package ];

  packages = [
    pkgs.uv
    pkgs.nodejs
    packageEnv.rust.rust-analyzer
  ]
  # If Python null, the inputsFrom interpreter will be used
  ++ pkgs.lib.optional (python != null) python;

  env = {
    # tox-uv otherwise prefers the UV wheel bundled with its Python package.
    TOX_UV_PATH = "${pkgs.uv}/bin/uv";
  }
  // pkgs.lib.optionalAttrs (python != null) {
    UV_PYTHON = python.interpreter;
    UV_PYTHON_DOWNLOADS = "never";
    PYO3_PYTHON = python.interpreter;
  };

  shellHook = ''
    unset PYTHONPATH
  ''
  # Patch in library paths for runtime libraries (mainly ffmpeg)
  + pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
    export LD_LIBRARY_PATH="${nativeLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  ''
  + pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isDarwin ''
    export DYLD_LIBRARY_PATH="${nativeLibraries}''${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
  '';
}
