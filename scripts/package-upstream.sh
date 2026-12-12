#!/usr/bin/env bash
# Retain Python sources, notices and only the two required SOMA skeletons.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dest="$PWD/.build/upstream"
mkdir -p "$dest"
build_prefix="$PWD/.pixi/envs/build"
cd upstream
cp LICENSE ATTRIBUTIONS.MD "$dest/"
cp --parents kimodo/*.py "$dest/"
find kimodo/{model,motion_rep,skeleton,exports} -name '*.py' -exec cp --parents {} "$dest/" \;
cp --parents kimodo/assets/skeletons/somaskel{30,77}/joints.p \
    kimodo/assets/skeletons/somaskel77/{bvh_joints.p,standard_t_pose_global_offsets_rots.p,relaxed_hands_rest_pose.npy} "$dest/"
# Copy native build dependency notices from the same locked Conda packages.
"$build_prefix/bin/python" - "$dest" <<'PY'
import json
from pathlib import Path
import shutil
import sys

licenses = Path(sys.argv[1]) / "licenses"
required = {"pybind11", "eigen", "simde"}
for entry in Path(sys.prefix, "conda-meta").glob("*.json"):
    meta = json.loads(entry.read_text())
    if meta.get("name") in required:
        name = meta["name"]
        original = Path(meta["extracted_package_dir"]) / "info/licenses"
        shutil.copytree(original, licenses / name, dirs_exist_ok=True)
        required.remove(name)
if required:
    raise SystemExit("Missing license metadata for " + ", ".join(sorted(required)))
PY
