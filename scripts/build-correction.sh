#!/usr/bin/env bash
# Run from the independent Pixi build environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
test -f upstream/MotionCorrection/CMakeLists.txt || { echo 'Run bash scripts/upstream.sh first' >&2; exit 1; }
prefix=$(python -c 'import sys; print(sys.prefix)')
cmake -S native -B .build/correction -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_INSTALL_PREFIX="$PWD/.native" -DPython3_EXECUTABLE="$prefix/bin/python" \
    -DUPSTREAM_CORRECTION="$PWD/upstream/MotionCorrection" -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build .build/correction --parallel "${BUILD_JOBS:-2}"
cmake --install .build/correction
test -f .native/python/motion_correction/__init__.py
