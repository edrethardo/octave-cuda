# Octave-CUDA

**v0.1, experimental research code.**

A port of the **Octave 3-bit KV cache** from vLLM's AMD backend (`ROCM_OCTAVE`, HIP) to **NVIDIA CUDA**, tuned for one
**RTX 3090** (Ampere, sm_86, 24 GB), and wired into vLLM as an attention backend `CUDA_OCTAVE` and as the main KV cache
of Qwen4's sparse attention (QSA).

> **Credit.** Octave was designed and created by **Miguel Ángel Hidalgo Mora** ([@JartX](https://github.com/JartX),
> [Neurothic.io](https://neurothic.io) / INCloud Solutions), with key contributions from **Tun Jian Tan**
> ([@tjtanaa](https://github.com/tjtanaa)) and **EmbeddedLLM**. The format, the codebooks and the original HIP kernels
> are theirs (vLLM RFC [#59773](https://github.com/vllm-project/vllm/issues/59773), PR
> [#59774](https://github.com/vllm-project/vllm/pull/59774)). This repository is an independent CUDA port of that work
> and is not affiliated with them.

Target workload: **Qwen4-35B-A3B** (int4 AutoRound) with long context for coding agents on a single consumer GPU.
With Octave the 3090 serves a 491,520-token window with the standard flags (524,288 with one sequence); fp8 KV stops
near 213K.

> Independent and unofficial: not affiliated with or endorsed by the vLLM project, AMD, NVIDIA or Qwen. The upstream
> Octave format and HIP kernels are described in vLLM RFC [#59773](https://github.com/vllm-project/vllm/issues/59773).

## What is in here

- `include/`, `src/`: CUDA kernels, built as a separate PyTorch extension `_octave_cuda_C` (JIT, sm_86):
  - cache store (Walsh–Hadamard rotation, LUT quantisation, scales), **byte-identical** to the PyTorch reference;
  - reference decode and a tensor-core decode/verify kernel (`mma.sync`, 1–8 query tokens per request);
  - `octave_decode_sparse`: reads the QSA indexer's block ids and vLLM's block table directly (no gather buffer),
    with the output gate fused into the merge kernel, and a two-token tile mode for prefill.
- `octave_cuda/build.py`: builds/loads the extension.
- `reference/rocm_octave.py`: the upstream PyTorch reference of the format (unchanged copy, checked by
  `tests/test_reference_provenance.py`), the oracle of all tests.
- `tests/`: kernel tests against the oracle (golden bytes, random slots, decode/verify/sparse), vLLM backend tests.
- `patches/0002–0009`: patch series for vLLM `16d57e9e` (see below).
- `scripts/`: venv setup, patch application, serving, model download, manifest. `benchmarks/`: the end-to-end
  matrix runner (`vllm bench serve`) and a small practice task set (code with pytest, tool calls, long context).
- `docs/WRITEUP.md`: what was done and measured, phase by phase. `results/summary/*.csv`: the key figures behind the
  tables below (raw logs are not part of this repository).

### vLLM patch series (base: vLLM `16d57e9e7d2d`, 0.35.0rc1.dev324)

| Patch | What |
|---|---|
| 0002 | `CUDA_OCTAVE` attention backend (registry, platform, ops wrapper) |
| 0003 | Qwen4Exp QSA (NVIDIA): Octave formats as the main KV cache |
| 0004 | QSA selection resolved inside the kernel (`octave_decode_sparse`) |
| 0005 | output gate fused into the merge kernel, int64 positions read directly |
| 0006 | Qwen4Exp MTP drafter shares `embed_tokens`/`lm_head` with the target instead of loading copies |
| 0007 | DFlash drafter builds no `embed_tokens`/`lm_head` when the checkpoint ships none |
| 0008 | PLE disk offload: gather rows from `MADV_RANDOM` mappings over a thread pool |
| 0009 | PLE disk offload: read the next prefill chunk's rows in the background |

0006–0009 are independent of Octave and also help fp8/bf16 KV.
DFlash2 speculative decoding with Qwen4 needs the auxiliary hidden-state taps that the pinned vLLM lacks. They are
not part of this repository; vLLM PR [#72364](https://github.com/vllm-project/vllm/pull/72364) adds them upstream
(open at the time of writing). Octave without a drafter and with MTP works on the pinned vLLM.

## Tested GPUs

| GPU | What ran |
|---|---|
| RTX 3090 (sm_86, 24 GB, power limit 280 W), driver 580 | everything: kernel tests, compute-sanitizer, end-to-end serving and all measurements below; the Quickstart below was run from a fresh clone up to the chat answers |
| RTX 3500 Ada laptop GPU (sm_89, 12 GB) | kernel build and kernel tests only (the sm_86 build runs on sm_89); too small for the 35B model |

Other GPUs are untested. Only sm_86 code is built (`-gencode arch=compute_86,code=sm_86`).

## Results (one RTX 3090, power limit 280 W, Qwen4-35B-A3B int4 AutoRound)

All numbers were measured with vLLM `16d57e9e`, torch 2.14 + cu132, alternating runs against an fp8-KV control arm
(ABAB). Format `octave_k3v3_compact` = 196 B per token and KV head (3,920 B per token for this model's KV; fp8
10,240 B, bf16 20,480 B). Details and the other formats: `docs/WRITEUP.md`.

| | Octave (k3v3 compact) | fp8 KV |
|---|---|---|
| KV pool, max model length | **511,360 tokens**, 256K context starts; a 491,520 window found 12/12 needles up to 520K prompt tokens | 213,248 tokens, 256K does not start |
| Decode, 32K, no speculation | 140.1 tok/s (99.5 % of fp8); 140.2 tok/s at 256K; 129–130 tok/s after a 520K prompt | 140.7 tok/s |
| Prefill 8K / 30K / 120K | 93.6 / 95.5 / 97.2 % of fp8 | 100 % |
| MTP, 32K (code / prose) | ~208 / 177 tok/s (97 %), pool 1.54× | ~214 / 182 tok/s |
| DFlash2, 24K (code / prose) | ~287 / 194 tok/s (~102 %), pool 2.15× | ~281 / 192 tok/s |
| 8 concurrent 32K requests | **113–116 % of fp8** output tok/s, 0 preemptions, TTFT p50 8.3 s | 3 preemptions per run, TTFT p50 27 s |
| 4 concurrent 63K requests | all 4 served | 3 served |

### Quality (protocol of RFC #59773, `results/summary/quality_*.csv`)

Reference bf16 KV; its noise band comes from bf16 runs after a server restart (vLLM is not bit-identical across
restarts). At 128K the reference is fp8 (bf16 does not fit). No speculative decoding.

| KV cache | GSM8K, 1319 questions, greedy | Δ NLL vs reference, 4K / 32K / 128K (nats per token) | NIAH 32K / 64K / 126K |
|---|---|---|---|
| bf16 (3 restarts) | 93.86 / 93.63 / 94.16 % | restart noise −0.0004 / −0.0001 / +0.0001 | 4/4 / – / – |
| fp8 | 94.62 % | +0.0003 / +0.0003 / reference | 4/4 / 7/8 / 15/16 |
| `octave_k3v4` | 93.71 % | +0.0011 / +0.0016 / +0.0018 | 4/4 / 7/8 / 14/16 |
| `octave_k3v3` | 94.01 % | +0.0016 / +0.0028 / +0.0030 | 4/4 / 7/8 / 14/16 |
| `octave_k3v3_compact` | 94.24 % | +0.0047 / +0.0044 / +0.0050 | 4/4 / 7/8 / 15/16; 16/16 at 233K, 15/16 at 429K |

GSM8K cannot tell any format from bf16 (McNemar p ≥ 0.23). The NLL separates the formats in the RFC's order
(k3v4 < k3v3 < compact); the excess stays nearly flat from 32K to 128K. Every NIAH miss returned a look-alike key's
value; the 64K/126K Canopus miss happens with fp8 too.

Kernel level: the cache store is bit-identical to the reference on 1,416 of 1,416 golden slots; the reference decode
has a max. relative L2 error of 1.98e-3 (cosine ≥ 0.999998). compute-sanitizer (memcheck, racecheck, initcheck,
synccheck) reports 0 errors, with positive controls that fail on purpose.

Patches 0006/0007 free 1.20 GiB (MTP) and 1.9 GiB (DFlash2) of weights; with them fp8 + MTP starts at 32K and
DFlash2 fits on a 3090 at all. Patches 0008 + 0009 raise prefill with PLE disk offload by about 20–25 % and another
6–9 % (both KV formats).

## Limits

- Only sm_86 is built; only head size 256 with 64 RoPE dims (the Qwen3.5–Qwen4 attention shape), like upstream
  Octave. Tested end to end with one model (Qwen4-35B-A3B int4 AutoRound) on one GPU type.
- Dense single-token decode is slower than Triton fp16 (0.56–0.60×); Qwen4's QSA always takes the sparse path, where
  Octave matches fp8. Decode is as fast as fp8, not faster: the gain is room (context, concurrency, prefix cache).
- Prefill is 94–97 % of fp8, not 100 %.
- `octave_k3v3_compact` costs +0.004–0.005 nats/token of NLL against the reference; `octave_k3v4` costs +0.002 at
  32K/128K and gives a smaller pool.
- 524,288 tokens start only with `MAX_NUM_SEQS=1 CG_MAX=4`; MTP does not start at 491,520 or above.
- vLLM at temperature 0 was not deterministic across server restarts in our setup, so output equality with and
  without a drafter could not be shown.
- The kernels are a separate extension loaded at runtime, not part of vLLM's CMake build.

## Quickstart

Requirements: Linux x86_64, an sm_86 GPU with 24 GB for serving (we used driver 580), 16 GB RAM (+ swap),
[`uv`](https://docs.astral.sh/uv/), ~60 GB free disk under `$OCTAVE_BASE` (model 41.6 GB, venv 9.2 GB, uv cache
9.5 GB). No system CUDA toolkit and no root are needed: nvcc comes as a pip wheel into the venv.

```bash
git clone https://github.com/edrethardo/octave-cuda.git && cd octave-cuda
export OCTAVE_BASE=$HOME/octave-cuda-data       # venv, model, caches and logs go here (not into the clone)
bash scripts/setup_box_venv.sh                  # uv venv: Python 3.12, vLLM 16d57e9e wheel (cu132), nvcc wheel, pytest
tail -3 $OCTAVE_BASE/logs/setup_venv.log        # ends with "DONE"
```

Kernels and tests (CPU tests always; kernel GPU tests need an sm_86 or newer Ampere/Ada GPU, the vLLM backend
tests an sm_86 GPU and the patched venv):

```bash
source $OCTAVE_BASE/octave.env                  # CUDA_HOME = nvcc wheel shim, venv on PATH
python -c "import octave_cuda.build as b; b.load(verbose=True)"   # JIT build, about 1 min
bash scripts/apply_cuda_octave_patches.sh       # patches 0002-0009 into the venv's vLLM (serve_octave.sh does it too)
python -m pytest -q -m "not long" -rs tests
```

Model (41 files, 41.6 GB = 38.8 GiB; 20.5 GB of it are the fp8 PLE/Engram tables `ple-fp8-*.safetensors`, which vLLM
reads from disk instead of VRAM). The download is resumable and checks every file's size and SHA-256:

```bash
bash scripts/download_model.sh                  # -> $OCTAVE_BASE/models/Qwen4-35B-A3B-int4-AutoRound
tail -1 $OCTAVE_BASE/models/Qwen4-35B-A3B-int4-AutoRound/.download.log   # "DONE all files ok"
```

Serve (foreground; applies patches 0002–0009 to the venv, builds the kernels if needed, then starts vLLM on
127.0.0.1:8011; ready when `curl -sf http://127.0.0.1:8011/health` succeeds. In our from-scratch test the first start
took 237 s including the patches and the kernel build; later starts take about 60–65 s):

```bash
bash scripts/serve_octave.sh --kv octave_k3v3_compact --max-len 262144
# up to 491,520: --max-len 491520;  524,288: MAX_NUM_SEQS=1 CG_MAX=4 bash scripts/serve_octave.sh ... --max-len 524288
# MTP: --spec mtp;  fp8 comparison: --kv fp8
```

The serve flags follow the model card plus the sm_86 rules from vLLM issue
[#71952](https://github.com/vllm-project/vllm/issues/71952) (`indexer_kv_dtype bf16`, `--mamba-ssm-cache-dtype
bfloat16`, no shared-prefix Mamba checkpoint, no compilation mode 3). Undo the patches with
`bash scripts/apply_cuda_octave_patches.sh --revert`.

### Using the OpenAI API

The served model name is `qwen4-35b-a3b`. Thinking is on by default; turn it off per request with
`chat_template_kwargs`.

```bash
curl -s http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a Python function is_prime(n)."}],
  "max_tokens": 256, "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}}'
```

```python
from openai import OpenAI  # pip install openai

client = OpenAI(base_url="http://127.0.0.1:8011/v1", api_key="unused")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    max_tokens=128, temperature=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(r.choices[0].message.content)
```

Tool calls (`tools=[...]`) work as well (`--enable-auto-tool-choice --tool-call-parser qwen4` are set).

### Pitfalls seen in a from-scratch install

- `OCTAVE_BASE` must not be the clone itself; it holds a 9 GB venv and the 42 GB model.
- The kernel build needs nvcc of torch's CUDA major (13): use `source $OCTAVE_BASE/octave.env`, not a system CUDA 12
  toolkit. `serve_octave.sh` picks the shim up by itself.
- A model that is already on disk can be linked instead of downloaded:
  `mkdir -p $OCTAVE_BASE/models && ln -s <dir> $OCTAVE_BASE/models/Qwen4-35B-A3B-int4-AutoRound`.
- Run one vLLM server per GPU; stop the server (Ctrl-C) before starting another configuration.

## DFlash2 drafter

The DFlash2 drafter [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is
Apache-2.0 since revision `162f0a55`; download it from the original repository (`scripts/download_hf.sh` with
`scripts/drafter_files.tsv`, pinned to that revision). Its weights and our 4-bit conversion are not included here; see
`THIRD_PARTY.md`.

## How this was built

The kernels, tests and patches were written with AI coding agents under human direction and review. Every number
above comes from a measurement on the hardware described; every kernel change was gated by tests against the
reference, mutation tests (deliberately broken kernels must fail) and compute-sanitizer.

## Licence

Apache License 2.0 (`LICENSE`). Origins of the vLLM-derived files: `NOTICE`. Models: `THIRD_PARTY.md`.

Octave itself: designed and created by Miguel Ángel Hidalgo Mora (@JartX, Neurothic.io / INCloud Solutions), with key contributions from Tun Jian Tan (@tjtanaa) and EmbeddedLLM.
