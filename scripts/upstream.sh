#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
revision=e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
if [[ ! -e upstream ]]; then
    git init -q upstream
    git -C upstream remote add origin https://github.com/nv-tlabs/kimodo.git
fi
if [[ ! -e upstream/.git ]]; then
    echo "The upstream directory is not a checkout. It has been left untouched." >&2
    exit 1
fi
if ! git -C upstream rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C upstream fetch --depth 1 origin "$revision"
    git -C upstream checkout -q --detach "$revision"
fi
if [[ "$(git -C upstream rev-parse HEAD)" != "$revision" ]] ||
   [[ -n "$(git --no-optional-locks -C upstream status --porcelain --untracked-files=normal)" ]]; then
    echo "Expected a clean nv-tlabs/kimodo checkout at $revision" >&2
    exit 1
fi
printf 'Kimodo %s\n' "$revision"
