# SPDX-License-Identifier: Apache-2.0
"""JIT build/load of the _octave_cuda_C torch extension (sm_86).

CUDA_HOME must point to a CUDA toolkit with the same major version as torch
(e.g. the nvidia-cuda-nvcc wheel inside the venv, see ADR 0001 §4). The build
directory defaults to <repo>/build/ext (gitignored); override with
OCTAVE_CUDA_BUILD_DIR.
"""

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [
    ROOT / "src" / "cache_store" / "store.cu",
    ROOT / "src" / "decode" / "decode.cu",
    ROOT / "src" / "decode" / "decode_mma.cu",
    ROOT / "src" / "torch_bindings.cpp",
]
# No -std flag: torch >= 2.10 headers require C++20 and torch.utils.cpp_extension
# sets it; the kernel code itself only uses C++17 features.
CUDA_FLAGS = [
    "-O3",
    "-gencode=arch=compute_86,code=sm_86",
    # The reference rounds every product separately: no FMA contraction.
    "-fmad=false",
    "-lineinfo",
]

_loaded = False


def load(verbose: bool = False, sanitizer_control: bool = False):
    """Builds (if needed) and loads the extension; returns torch.ops._octave_cuda_C.

    sanitizer_control=True builds a separate, deliberately broken variant
    (-DOCTAVE_SAN_CONTROL: no block-table guard, no barrier before the softmax)
    for the compute-sanitizer positive control. Never load both in one process.
    """
    global _loaded
    if not _loaded:
        from torch.utils.cpp_extension import load as _load

        # Only sm_86 (the flags below); keeps torch from adding its default archs.
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

        build_dir = Path(os.environ.get("OCTAVE_CUDA_BUILD_DIR", ROOT / "build" / "ext"))
        flags = list(CUDA_FLAGS)
        name = "_octave_cuda_C"
        if sanitizer_control:
            build_dir = build_dir.with_name(build_dir.name + "-sancontrol")
            flags.append("-DOCTAVE_SAN_CONTROL")
            name = "_octave_cuda_C_sancontrol"
        # OCTAVE_CUDA_EXTRA_FLAGS (P5b): diagnostics builds, e.g. -DOCTAVE_PHASE_CLOCK;
        # they get their own build dir and library name.
        extra = os.environ.get("OCTAVE_CUDA_EXTRA_FLAGS", "").split()
        if extra:
            tag = "".join(c if c.isalnum() else "_" for c in "_".join(extra)).strip("_").lower()
            build_dir = build_dir.with_name(f"{build_dir.name}-{tag}")
            flags += extra
            name = f"{name}_{tag}"
        build_dir.mkdir(parents=True, exist_ok=True)
        _load(
            name=name,
            sources=[str(s) for s in SOURCES],
            extra_include_paths=[str(ROOT / "include")],
            extra_cflags=["-O2"],
            extra_cuda_cflags=flags,
            build_directory=str(build_dir),
            is_python_module=False,
            verbose=verbose,
        )
        _loaded = True
    return torch.ops._octave_cuda_C


FMT = {"octave_k3v4": 4, "octave_k3v3": 3, "octave_k3v3_compact": 3 + 16}
