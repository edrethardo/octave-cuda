#!/usr/bin/env bash
# CPU checks of the runtime environment, no GPU context:
#  1. versions in the venv (python, torch + CUDA, vLLM, nvcc)
#  2. Qwen4 config of the checkpoint: layer_types after loading with transformers (QSA types expected)
#  3. DFlash2 patch (if present): stock SHA of the two vLLM files in the venv = pinned commit?
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/config/local.env" ] && . "$ROOT/config/local.env"
BASE="${OCTAVE_BASE:-$HOME/octave-cuda-data}"
VENV="${OCTAVE_VENV:-$BASE/venv}"
MODEL="${OCTAVE_MODEL:-$BASE/models/Qwen4-35B-A3B-int4-AutoRound}"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
"$VENV/bin/python" - "$MODEL" <<'PY'
import collections, importlib.metadata as md, sys
import torch, vllm, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| vllm", vllm.__version__, "| transformers", transformers.__version__)
for p in ("nvidia-cuda-runtime", "nvidia-cuda-nvcc", "flashinfer-python", "triton"):
    try:
        print(" ", p, md.version(p))
    except md.PackageNotFoundError:
        print(" ", p, "missing")
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)
t = getattr(cfg, "text_config", cfg)
print("config", type(t).__name__, "layer_types", dict(collections.Counter(getattr(t, "layer_types", []) or [])))
PY
nvcc=$(find "$VENV" -path '*/bin/nvcc' -type f | head -1); echo "nvcc: ${nvcc:-missing}"
[ -n "$nvcc" ] && "$nvcc" --version | tail -1
SP=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
sha256sum "$SP/vllm/model_executor/models/config.py" "$SP/vllm/models/qwen4_exp/nvidia/model.py" | cut -c1-16
[ -f "$ROOT/scripts/apply_dflash2_patch.sh" ] && grep -E '^(STOCK|DONE)[12]=' "$ROOT/scripts/apply_dflash2_patch.sh" | cut -c1-22
