{
  description = "rlcv — reading-list computer vision: page photos -> annotated columns -> iPad PDF";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in
      {
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            uv        # python + deps (pyobjc Vision bindings, optional mlx-vlm)
            typst     # PDF typesetting
            just      # command surface
            jq
          ];
          shellHook = ''
            # uv manages its own CPython so pyobjc/mlx wheels match the host macOS
            export UV_PYTHON_PREFERENCE=only-managed
          '';
        };
      });
}
