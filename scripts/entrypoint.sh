#!/usr/bin/env bash
set -e
umask 077
if [[ "${KIMODO_BOOTSTRAP:-0}" == 1 ]]; then
    # Prefetching and serving may share one named volume. Never write the model directory.
    exec 9>.pixi/.initialize.lock
    flock 9
    stamp=$(sha256sum pixi.toml pixi.lock | sha256sum | cut -d' ' -f1)
    if [[ ! -x .pixi/envs/default/bin/python || ! -f .pixi/.ready || $(cat .pixi/.ready) != "$stamp" ]]; then
        echo "Installing the locked Python and CUDA runtime into the local volume." >&2
        pixi install --locked
        .pixi/envs/default/bin/python -c "import torch, motion_correction, kimodo, kimodo_api.api"
        printf '%s\n' "$stamp" >.pixi/.ready
    fi
    exec 9>&-
fi
if [[ "${1:-}" == init ]]; then
    echo 'Kimodo runtime is ready.'
    exit 0
fi
if [[ "${1:-}" == weights ]]; then
    shift
    exec python -m kimodo_api.weights "$@"
fi
if [[ "${1:-}" != serve ]]; then
    exec "$@"
fi
if [[ "${KIMODO_DEVICE:-auto}" == ascend || -n "${CANN_ROOT:-}" ]]; then
    root=${CANN_ROOT:-/usr/local/Ascend/cann-9.2.1}
    if [[ ! -r "$root/set_env.sh" || ! -d /usr/local/Ascend/driver/lib64 ]]; then
        echo "Mount a compatible CANN tree and host driver to run Ascend inference." >&2
        exit 2
    fi
    source "$root/set_env.sh"
    export ASCEND_HOME_PATH="$root" ASCEND_OPP_PATH="$root/opp"
    export LD_LIBRARY_PATH="$root/lib64:$root/lib64/plugin/opskernel:$root/lib64/plugin/nnengine:$root/opp/built-in/op_impl/ai_core/tbe/op_tiling:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PATH="$PWD/.pixi/envs/default/bin:$PATH"
    # Compose exposes just the selected physical chip. The worker uses logical index zero.
    export ASCEND_DEVICE_ID=0
fi
exec python -m kimodo_api
