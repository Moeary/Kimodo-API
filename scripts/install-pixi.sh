#!/usr/bin/env bash
# Install a checked Pixi binary into this checkout. No shell/profile changes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
version=0.86.0
case "$(uname -sm)" in
  "Linux x86_64") arch=x86_64; digest=2cc953162d7e5d2023d2063743c7c7a1a1f3230d603e25203943246309803479 ;;
  "Linux aarch64") arch=aarch64; digest=48e8d872a91128a0340cab0a3daa0318fc725196a243b1405ce1c3be77b49325 ;;
  *) echo 'Expected GNU/Linux x86_64 or aarch64' >&2; exit 2 ;;
esac
mkdir -p .tools
if [[ -x .tools/pixi && "$(.tools/pixi --version)" == "pixi $version" ]]; then exit 0; fi
archive=$(mktemp .tools/pixi.XXXXXXXX.tar.gz)
trap 'rm -f -- "$archive"' EXIT
curl -fsSL --connect-timeout 15 --retry 3 --proto '=https' --proto-redir '=https' \
  "https://github.com/prefix-dev/pixi/releases/download/v$version/pixi-$arch-unknown-linux-musl.tar.gz" -o "$archive"
echo "$digest  $archive" | sha256sum -c -
tar -xzf "$archive" -C .tools pixi
.tools/pixi --version
