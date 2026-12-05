#!/usr/bin/env bash
# Portable process adapter; historical wrapper provenance is retained outside this public release.
set -euo pipefail
PART3_PROJECT_ROOT=${CV_PART3_PROJECT_ROOT:?project root}
PART3_CODE_ROOT=${CV_PART3_SOURCE_ROOT:?source root}
for PART3_PROXY_KEY in $(compgen -e); do
  if [[ ${PART3_PROXY_KEY,,} == *_proxy ]]; then unset "$PART3_PROXY_KEY"; fi
done
unset LD_PRELOAD PYTHONHOME
export NO_PROXY='*' no_proxy='*' PYTHONNOUSERSITE=1
PART3_AGENT_PYTHON=${CV_AGENT_PYTHON:-$PART3_PROJECT_ROOT/envs/part3-agent-qwen35-27b/bin/python}
[[ -x "$PART3_AGENT_PYTHON" ]] || { echo 'Set CV_AGENT_PYTHON to the isolated Qwen3.5 Python interpreter.' >&2; exit 2; }
PART3_AGENT_SITE=${CV_AGENT_BASE_SITE:-$("$PART3_AGENT_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')}
PART3_AGENT_LIBRARIES=()
for PART3_LIBDIR in "$PART3_AGENT_SITE"/nvidia/*/lib "$PART3_AGENT_SITE/torch/lib"; do
 [[ ! -d "$PART3_LIBDIR" ]] || PART3_AGENT_LIBRARIES+=("$PART3_LIBDIR")
done
if [[ -n ${CV_AGENT_CUDA_HOME:-} ]]; then
 export CUDA_HOME="$CV_AGENT_CUDA_HOME"
 export PATH="$CUDA_HOME/bin:$PATH"
 [[ ! -d "$CUDA_HOME/lib64" ]] || PART3_AGENT_LIBRARIES+=("$CUDA_HOME/lib64")
else
 unset CUDA_HOME
fi
export LD_LIBRARY_PATH=$(IFS=:; echo "${PART3_AGENT_LIBRARIES[*]}")
export PYTHONPATH="$PART3_CODE_ROOT/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export HF_HOME="$PART3_PROJECT_ROOT/cache/agent/huggingface"
export TRITON_CACHE_DIR="$PART3_PROJECT_ROOT/cache/agent/triton"
export CUDA_CACHE_PATH="$PART3_PROJECT_ROOT/cache/agent/cuda"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec "$PART3_AGENT_PYTHON" "$@"
