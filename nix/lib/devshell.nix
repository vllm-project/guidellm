{ pkgs, perSystem, ... }:
let
  nativeLibraries = pkgs.lib.makeLibraryPath perSystem.self.default.runtimeLibraries;
in
{
  devshell.packagesFrom = [ perSystem.self.default ];

  env = [
    # Uncomment these entries to use the Nix-provided Python interpreter in UV.
    # {
    #   name = "UV_PYTHON";
    #   value = perSystem.self.python.interpreter;
    # }
    # {
    #   name = "UV_PYTHON_DOWNLOADS";
    #   value = "never";
    # }
  ]
  # Patch in ffmpeg and other runtime libraries to OS library path
  ++ pkgs.lib.optional pkgs.stdenv.hostPlatform.isLinux {
    name = "LD_LIBRARY_PATH";
    eval = ''"${nativeLibraries}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'';
  }
  ++ pkgs.lib.optional pkgs.stdenv.hostPlatform.isDarwin {
    name = "DYLD_LIBRARY_PATH";
    eval = ''"${nativeLibraries}''${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"'';
  };
}
