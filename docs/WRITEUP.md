# Octave-CUDA: a 3-bit KV cache for Qwen4 on one RTX 3090

Project period: 5–8 December 2026. Every number below was measured on the hardware described; the key figures are in
`results/summary/*.csv`, the raw logs are not part of this repository. Where only one run exists, this is stated.

## 1. Goal

**Octave** is a 3-bit KV cache in vLLM. Until now it ran only on AMD (HIP, RDNA3/CDNA). The goal was to port it to
**NVIDIA CUDA** for an **RTX 3090** (Ampere, sm_86, 24 GB) and to serve **Qwen4-35B-A3B** (int4 AutoRound) in **vLLM**
with long context for coding agents, with speculative decoding (MTP, DFlash2) where possible.

Before starting we looked for existing solutions. There was no CUDA port of Octave. The nearest alternatives were
TurboQuant (Triton; at the vLLM commit we used it is not enabled for Qwen4's QSA layers) and KVarN (PR dormant).

Priorities: correctness > reproducible measurement > memory > speed.

Octave itself was designed and created by Miguel Ángel Hidalgo Mora (@JartX, Neurothic.io / INCloud Solutions), with key contributions from Tun Jian Tan (@tjtanaa) and EmbeddedLLM; this project is an independent CUDA port.

## 2. Summary

- **Qwen4 runs on a single 3090 in vLLM with Octave KV.** The KV pool reaches **511,360 tokens**, fp8 only 213,248.
  A 256K window starts with Octave, not with fp8. With the standard flags the largest window that starts is
  **491,520**; **524,288** starts with one sequence and smaller CUDA graphs.
- **Decode** is as fast as fp8: 140.1 vs 140.7 tok/s (99.5 %) at 32K, 140.2 tok/s at 256K, 129–130 tok/s after a
  520K-token prompt.
- **Prefill** reaches 93.6 / 95.5 / 97.2 % of fp8 (8K / 30K / 120K) and stays at 5.1–5.4K tok/s from 300K to 520K.
- **Speculative decoding:** MTP with Octave is at 97 % of fp8 with MTP, with a 1.54× pool; DFlash2 at ~102 % of fp8
  with a 2.15× pool. Our patches are what make DFlash2 fit on the 3090 at all.
- **Concurrency:** with 8 concurrent 32K requests Octave is **13–16 % faster than fp8**, without preemptions (fp8:
  3 per run); TTFT p50 8.3 s instead of 27 s. 4 × 63K at once: Octave serves all 4, fp8 3.
- **Quality (RFC protocol):** GSM8K cannot tell any Octave format from bf16. The NLL excess is +0.002 (k3v4) to
  +0.005 (compact) nats per token and nearly flat from 32K to 128K. Needle-in-a-haystack misses are look-alike keys,
  mostly shared with fp8.

## 3. Setup

- **Hardware:** RTX 3090 (24 GB, power limit 280 W), 15 GB RAM + 16 GB swap. Correctness tests also ran on an RTX 3500
  Ada laptop GPU (sm_89).
- **Software:** vLLM `16d57e9e`, torch 2.14 + cu132, transformers 5.25.1; kernels as a JIT extension, sm_86,
  `mma.sync`.
- **Model:** MKRWW/Qwen4-35B-A3B-int4-AutoRound @ `388cfc7`: 40 layers (10 QSA with indexed attention, 30 linear
  attention), 2 KV heads, head_dim 256. The fp8 PLE/Engram tables (20.5 GB) are read from disk.
- **Format:** Octave compact K3V3 = 196 B per token and KV head, i.e. 3,920 B per token of model KV (fp8 10,240 B,
  bf16 20,480 B).
- **Integration:** patch series 0002–0009 on the vLLM commit, backend `CUDA_OCTAVE`, Apache-2.0 with the origin of
  the vLLM parts noted in `NOTICE`.
- **Rules for 3090 + Qwen4** (vLLM issue #71952): `indexer_kv_dtype bf16`, `mamba-ssm-cache-dtype bfloat16`, no Mamba
  shared-prefix checkpoint, no compilation mode 3.

## 4. Phases and results

### P0: baseline and integration strategy

Stock vLLM on the 3090, no compilation, 15/15 runs:

| KV | tok/s without speculation | pool at 32K |
|---|---|---|
| bf16 | 151.5 | 95,495 |
| fp8 | 141.1 | 156,392 |

fp8 with MTP at 16K: 214 tok/s code, 181 prose, acceptance length 2.20. At the vLLM commit the MTP drafter duplicates
the embedding and lm_head (+1.2 GiB), so fp8 with MTP did not start at 32K. Decisions: port the HIP kernels instead of
a new design; vLLM, not llama.cpp; DFlash2 as main speculative method, MTP second.

### P1: cache store

- CUDA kernel that writes the packed cache: WHT rotation, LUT quantisation, scales.
- **Bit-identical** to the reference on 1,416 of 1,416 golden slots. In ~37,000 random slots, 8 differ by one fp16
  step in the scale (summation order).
- compute-sanitizer with all 4 tools: 0 errors; positive controls fire.

### P2: decode kernel (reference)

- Fused decode: unpack, QK, online softmax, PV, split merge, inverse WHT.
- Max. relative L2 error 1.98e-3, cosine ≥ 0.999998.
- A variant with int8 queries misses the gate (1.4–2.0e-2) and stays marked xfail.

### P3: optimised kernel (tensor cores)

Against Triton fp16 at 128K/256K:

| Case | Factor |
|---|---|
| verify q = 8 | 1.27× / 1.32× faster |
| q = 4 | 0.82× / 0.83× |
| q = 1 | 0.60× / 0.56× |
| sparse gather (q = 1 / q = 8), against Triton bf16 | 3.4× / 1.35× faster |

Go for verify and sparse gather; no-go for dense single-token decode, where Triton is faster. Logical memory traffic
is 5.2× below FP16.

### P4: vLLM backend `CUDA_OCTAVE`

- Qwen4 runs end to end with real weights on Octave KV. The QSA layer now reads the Octave main cache; before, vLLM
  stopped with "requires a BF16, FP8 or NVFP4 main KV cache".
- Pool at 32K: Octave 279,361, fp8 157,137 (1.78×), bf16 95,495 (2.9×). The factor is below 2.6× because the GDN
  state and the indexer live in the same pool.
- Functional probes passed: arithmetic, `is_prime` with 8 cases, a tool call, a needle at 32K.

### P5: QSA selection inside the kernel

- `octave_decode_sparse` reads the indexer's block ids and the block table directly, without an intermediate buffer.
- Decode from 113.7 to **136.4 tok/s** (fp8 140.9). Needles found at 128K and 250K.
- Context: Octave up to **511,360** tokens, fp8 up to 213,248.

### P5b: removing the remaining overhead

- Profile: the QSA path already ran in CUDA graphs. The 247 µs per step gap was `decode_mma` (+119 µs) and the output
  gate with dtype conversions (+98 µs).
- Gate moved into the merge kernel; address resolution once per 64-token block instead of per word: the kernel drops
  from 31.9 to 18.0 µs.
- Result: **140.1 vs 140.7 tok/s (99.5 % of fp8)** at 32K; 140.2 tok/s at 256K.

### P6: speculation, prefill, patch series

- **Drafters share embedding and lm_head with the target** (patches 0006/0007): saves 1.2 GiB (MTP) and 1.9 GiB
  (DFlash2). fp8 with MTP now starts at 32K; DFlash2 fits on the 3090 for the first time.
- **MTP with Octave** (32K): ~208/177 vs ~214/182 tok/s code/prose, i.e. 97 %, with 1.54× pool. At 256K 210/176 tok/s;
  fp8 with MTP reaches only 122,880.
- **DFlash2 with Octave** (24K): ~287/194 vs ~281/192 tok/s (≈ 102 %), with 2.15× pool. At 32K only Octave starts.
- **Packed prefill:** the gap was the attention over the packed prefix (58.9 instead of 21.7 ms per chunk). After the
  kernel rework 93.4 / 92.1 / 94.0 % of fp8; before 82.9 % at 30K.
- **4-bit drafter** (W4A16, round to nearest, no calibration): drafter 790 → 441 MB, acceptance 99.2 % of the BF16
  drafter, +3.0 / +4.6 % tok/s, pool +27 %, DFlash2 starts up to 192K instead of 128K. The converted weights are not
  distributed; `scripts/p6_drafter_w4_quant.py` makes them from the original drafter.

### P6c–P6e: prefill

- Neighbouring query tokens mostly select different blocks on random prompts (unique-block ratio 0.62–0.82). A tile
  kernel computes two tokens over the union of their selection: 10–19 % faster in the kernel. Prefill **93.6 / 95.5 /
  97.2 %** of fp8; the 98 % gate was not reached. Decode, MTP and DFlash2 unchanged.
- PLE disk offload: gathering rows from `MADV_RANDOM` mappings over a thread pool (0008) raises prefill by 20–25 %;
  reading the next chunk's rows in the background (0009) adds 6–9 %, for both KV formats.

### Practice task set

12 coding tasks with pytest, 7 multi-step tool tasks, long-context questions on numbered Python standard-library
sources, and one case with a later correction (`benchmarks/praxis`).

- 32K, code and tools: Octave 24/24 and 14/14; fp8 and bf16 23/24 and 14/14 each (the one miss is a model error).
- Harder long-context variant: Octave 69–70/72, fp8 67/72. 131K: all arms 48/48.
- 250K: only Octave starts, 20/24 right. Without a comparison arm model and cache errors cannot be separated.
- Side finding: the larger pool keeps long prompts in the prefix cache; a repeated 95K prompt answered after 0.9 s
  instead of 34 s.

### P7: quality protocol of RFC #59773

Each row is its own server start, `--max-num-batched-tokens 512`, `--gpu-memory-utilization 0.94`, no speculation.
Reference bf16 KV; its noise band comes from bf16 runs after a restart. Tolerances fixed before the runs: a format is
"within noise" if its Δ CI overlaps the noise band; GSM8K additionally McNemar p ≥ 0.05.

Protocol differences from the RFC: GSM8K with all 1319 questions, greedy, seed 42, 1024 max tokens (the RFC: 500
questions at T = 0.6); NLL from `prompt_logprobs` over PG-19 test books at 4K (32 documents), 32K (8) and 128K (3)
instead of one 380K document, which does not fit on 24 GB with a bf16 reference; 95 % CI by a paired bootstrap over
256-token blocks.

GSM8K (1319 questions, greedy; reference bf16 run 1):

| KV | correct | accuracy (95 % CI) | Δ vs bf16, points (95 % CI) | McNemar p |
|---|---|---|---|---|
| bf16 runs 1 / 2 / 3 | 1238 / 1235 / 1242 | 93.86 / 93.63 / 94.16 | run 2 −0.23 (−1.29 … +0.83), run 3 +0.30 (−0.76 … +1.36) | 0.78 / 0.68 |
| fp8 | 1248 | 94.62 (93.3 … 95.7) | +0.76 (−0.30 … +1.90) | 0.23 |
| octave_k3v4 | 1236 | 93.71 (92.3 … 94.9) | −0.15 (−1.29 … +0.99) | 0.90 |
| octave_k3v3 | 1240 | 94.01 (92.6 … 95.2) | +0.15 (−1.06 … +1.36) | 0.90 |
| octave_k3v3_compact | 1243 | 94.24 (92.8 … 95.4) | +0.38 (−0.91 … +1.67) | 0.64 |

All formats are within noise; greedy decoding differs across restarts (bf16 runs 1/2: 53 questions with a different
outcome).

NLL over the reference (nats per token, 95 % CI; reference bf16 at 4K/32K, fp8 at 128K):

| length (documents) | restart noise | fp8 | octave_k3v4 | octave_k3v3 | octave_k3v3_compact |
|---|---|---|---|---|---|
| 4K (32) | −0.00041 (−0.00165 … +0.00082) | +0.00034 (−0.00107 … +0.00168) | +0.00114 (−0.00056 … +0.00275) | +0.00160 (−0.00021 … +0.00336) | **+0.00468** (+0.00265 … +0.00694) |
| 32K (8) | −0.00011 (−0.00083 … +0.00061) | +0.00032 (−0.00048 … +0.00111) | **+0.00162** (+0.00051 … +0.00266) | **+0.00278** (+0.00155 … +0.00401) | **+0.00443** (+0.00320 … +0.00565) |
| 128K (3) | +0.00014 (−0.00042 … +0.00072) | reference | **+0.00175** (+0.00097 … +0.00252) | **+0.00298** (+0.00203 … +0.00381) | **+0.00495** (+0.00400 … +0.00585) |

Bold = CI outside the noise band. Reference NLL 2.4868 (4K), 2.2711 (32K), 2.1724 (128K). The order matches the RFC
(k3v4 < k3v3 < compact). The excess is about 2–3× that of the RFC's dense 27B model at 380K (+0.0009 / +0.0013 /
+0.0015) and about 10× below the RFC's own QSA figure (+0.040 for k3v3 on 8K documents); documents and lengths
differ, so these comparisons are rough.

NIAH (RFC layout: vLLM's Python source with 16 look-alike keys at 3–95 % depth):

| document (prompt tokens) | bf16 | fp8 | octave_k3v4 | octave_k3v3 | octave_k3v3_compact |
|---|---|---|---|---|---|
| 32,653 (4 keys) | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| 62,608 (8 keys) | – | 7/8 | 7/8 | 7/8 | 7/8 |
| 124,368 (16 keys) | – | 15/16 | 14/16 | 14/16 | 15/16 |
| 233,422 (16 keys) | – | – | – | – | 16/16 |
| 428,510 (16 keys) | – | – | – | – | 15/16 |

Every miss returned a look-alike key's value. Canopus → Capella happens in every arm including fp8 at 64K and 126K
(a model error). One key in 16 is within the noise of a test this size.

KV pool in the same runs: at max length 34,816 bf16 107,741, fp8 181,043, k3v4 294,646, k3v3 299,417, compact
325,529; at 135,168 fp8 234,095, k3v4 428,491, k3v3 464,695, compact 506,217. Peak VRAM 23,058–23,428 MiB, power
≤ 281 W at the 280 W limit.

### P8: concurrency (1 / 4 / 8 requests, 32K)

| | c = 1 | c = 4 | c = 8 |
|---|---|---|---|
| Octave / fp8 output tok/s | 95–96 % | 95–96 % | **113–116 %** |
| fp8 preemptions | 0 | 0 | 3 per run |
| TTFT p50 (Octave / fp8) | – | – | 8.3 s / 27 s |

- Speculation helps only single requests: MTP +7–11 %, DFlash2 +11–20 %. From c = 4 on it is −17 % to +1 %, because
  the drafter shrinks the pool; the acceptance does not drop.
- 4 × 63K at once: Octave serves all 4, fp8 3, bf16 1.
- Recommendation: one agent → Octave with DFlash2 (4-bit drafter); several agents in parallel → Octave without a
  drafter.

### P9: 512K context

| window | flags beyond the standard | result | KV pool (tokens) |
|---|---|---|---|
| Octave 524,288 | – | fails (13–14 KV blocks short after warmup) | – |
| fp8 524,288 | – | fails before warmup | – |
| Octave 524,288 | `--gpu-memory-utilization 0.98` | fails | – |
| **Octave 491,520** | – | **starts** | **510,976** |
| **Octave 524,288** | `--max-num-seqs 1`, CUDA graphs up to 4 | **starts** | **533,540** |
| Octave + MTP 491,520 / 524,288 | 1 sequence, graphs up to 4 | fails | – |

Needles (6-digit code at 10 / 50 / 90 % depth, greedy, prefix caching off):

| prompt tokens | window | found | TTFT s | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| 299,986 | 491,520 | 3/3 | 55.0–55.8 | 5,375–5,453 | 131.7–132.8 |
| 399,994 | 491,520 | 3/3 | 76.1–76.4 | 5,233–5,256 | 130.2–130.7 |
| 488,986 | 491,520 | 3/3 | 95.6–95.7 | 5,108–5,116 | 129.1–130.3 |
| 519,994 | 524,288 | 3/3 | 101.9–102.6 | 5,069–5,103 | 129.0–130.2 |

Long-context questions (numbered standard-library listing, 12 questions per prompt, seeds 1–5): 59/60 right at
~247K tokens, 58/60 at ~447K. No fp8 arm exists at these lengths. Host memory: vLLM RSS peak 5.9–7.7 GB, available
memory never below 11.7 GB, swap at most 2.4 GB during the model load.

## 5. Negative findings and limits

- **Dense single-token decode:** the Octave kernel is slower than Triton fp16 (0.56–0.60×). For Qwen4 this does not
  matter, because QSA always takes the sparse path.
- **Decode does not get faster than fp8,** only equally fast. The gain is room: more context, more concurrent
  requests, longer prefix-cache hits.
- **Prefill** is 94–97 % of fp8; the 98 % target was not reached.
- **MTP with Octave** is 3 % behind fp8 with MTP; whether acceptance or verify time causes it was not separated.
- **TurboQuant** does not run for Qwen4 QSA on NVIDIA at the vLLM commit used, so a direct comparison is missing.
- **vLLM is not deterministic at temperature 0 across server restarts:** only 10–13 of 22 answers were identical, so
  output equality with and without a drafter cannot be shown.
- **Nsight Compute** needs root on the test machine; kernel phases were measured with a `%globaltimer` diagnostics
  build.
- **Small samples:** many speculation and long-context values rest on 1–2 runs; the practice task set has n = 1 per
  row. Not measured: GSM8K at T = 0.6, the RFC's fp16 window (exists only in the ROCm QSA path), MTP/DFlash with Octave
  in the quality protocol.

## 6. Method

- Every phase had its own task with an agent worker; results were re-measured independently before acceptance (tests
  on an empty card under an exclusive GPU lock, key figures recomputed from the raw data).
- Gates before every merge: tests against the oracle, mutation tests (must fail), compute-sanitizer with all 4 tools
  and positive controls, end-to-end measurements alternating against fp8 (ABAB).
- Exclusive GPU access: before a measured run the lock is held alone and the card is empty. Long runs ran as systemd
  units.

## 7. Open

1. Repetitions for the speculation and long-context values; an 8K set for the concurrency measurement.
2. Prefill ≥ 98 %: measure the overlap on real agent prompts.
3. Whether a smaller prefill chunk lets 524,288 start with two sequences; the largest MTP window.
4. Upstream: the Octave CUDA backend as an RFC comment, the drafter-sharing patches as separate PRs.
