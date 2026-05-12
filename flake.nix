{
  description = "World Cup 2022 Player Style Analyzer - ML clustering and interactive dashboard";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
  };

  nixConfig = {
    substituters = [
      "https://nix-community.cachix.org"
      "https://cache.nixos.org/"
    ];
    trusted-public-keys = [
      "nix-community.cachix.org-1:mB9FSh9qf2dCimDSUo8Zy7bkq5CX+/rkCWyvRCYg3Fs="
      "cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY="
    ];
  };

  outputs = { self, nixpkgs }:
  let
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      system = system;
      config.allowUnfree = true;
    };
  in
  {
    devShells.x86_64-linux.default = pkgs.mkShell rec {
      python-packages = with pkgs.python312Packages; [
        pandas
        scikit-learn
        plotly
        dash
        requests
        beautifulsoup4
        matplotlib
        numpy
        gunicorn
      ];
      packages = with pkgs; [
        python312
      ] ++ python-packages;
      shellHook = ''
        echo "WC 2022 Analyzer environment ready"
        if which zsh &> /dev/null; then
          exec zsh
        fi
      '';
    };
  };
}