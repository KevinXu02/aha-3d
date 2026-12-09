#!/usr/bin/env bash
# Portable environment helper. Override paths before sourcing if needed.
export AHA3D_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -f "$AHA3D_ROOT/tools/env.local.sh" ]]; then
  source "$AHA3D_ROOT/tools/env.local.sh"
fi
export PYTHONPATH="$AHA3D_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${BLENDER_BIN:-}" ]]; then
  export BLENDER_BIN
elif command -v blender >/dev/null 2>&1; then
  export BLENDER_BIN="$(command -v blender)"
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc 2>/dev/null || echo 4)}"
# Use the same private runtime directory as directly launched Python workers.
_aha3d_runtime="$(python3 -c 'import os, aha3d; print(os.environ.get("XDG_RUNTIME_DIR", ""))')"
if [[ -n "$_aha3d_runtime" ]]; then
  export XDG_RUNTIME_DIR="$_aha3d_runtime"
fi
unset _aha3d_runtime
