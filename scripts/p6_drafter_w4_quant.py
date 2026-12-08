#!/usr/bin/env python3
"""P6 step 5 (P6): quantize the DFlash2 drafter to W4A16 (GPTQ layout, Marlin kernels in vLLM).

Only the seven linear projections of each drafter layer (q/k/v/o, gate/up/down) are quantized: symmetric int4,
group size 128 along the input dimension, no activation reordering. Everything else (fc, the conv kernel
projections, the candidate selector, norms) stays BF16. The default method is round-to-nearest with a per-group
MSE search over the clipping ratio (no calibration data); `--clip 1.0` gives plain max-abs RTN.

Output: a copy of the drafter directory with `model.safetensors` replaced by the packed tensors
(`<name>.qweight` int32 [in/8, out], `<name>.scales` fp16 [in/128, out], `<name>.qzeros` int32 [in/128, out/8]
with the GPTQ v1 zero 8 stored as 7) and a `quantization_config` (quant_method gptq) in `config.json`, which
vLLM's `get_draft_quant_config` reads from the draft checkpoint. The drafter has no licence on its model card:
the result stays local, never upload it.

    DRAFTER_SRC=<bf16 drafter dir> DRAFTER_DST=<output dir, path should contain "dflash"> \
        python scripts/p6_drafter_w4_quant.py [--clip auto|<ratio>] [--verify]

Also accepts --src/--dst. Writes `w4_report.json` next to the weights (per-tensor relative error).
"""
import argparse
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BITS, GROUP, PACK = 4, 128, 8
QMAX = 7  # symmetric int4: -8..7, the GPTQ zero point is 8
TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
CLIP_GRID = [1.0 - 0.025 * i for i in range(13)]  # 1.0 .. 0.70


def is_target(name: str) -> bool:
    return name.startswith("layers.") and name.endswith(".weight") and any(f".{t}." in name for t in TARGETS)


def quantize(w: torch.Tensor, clip: str):
    """w [out, in] -> int codes q [out, in] in 0..15 and scales s [out, in/GROUP] (float32)."""
    out_f, in_f = w.shape
    assert in_f % GROUP == 0 and out_f % PACK == 0, w.shape
    g = w.float().reshape(out_f, in_f // GROUP, GROUP)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    ratios = CLIP_GRID if clip == "auto" else [float(clip)]
    best_s, best_err = None, None
    for r in ratios:
        s = amax * r / QMAX
        deq = torch.clamp(torch.round(g / s), -8, 7) * s
        err = (deq - g).pow(2).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_s, best_err = s, err
        else:
            better = err < best_err
            best_s = torch.where(better, s, best_s)
            best_err = torch.where(better, err, best_err)
    s = best_s.half().float()  # the checkpoint stores fp16 scales: quantize against exactly those
    q = (torch.clamp(torch.round(g / s), -8, 7) + 8).to(torch.int32).reshape(out_f, in_f)
    return q, s.squeeze(-1)


def pack_rows(q: torch.Tensor) -> torch.Tensor:
    """q [n, m] int 0..15 -> [n/8, m] int32, nibble k of row-group i = row 8i+k (GPTQ qweight layout)."""
    n, m = q.shape
    q = q.reshape(n // PACK, PACK, m).to(torch.int64)
    packed = torch.zeros(n // PACK, m, dtype=torch.int64)
    for k in range(PACK):
        packed |= q[:, k, :] << (BITS * k)
    return (packed - ((packed >> 31) << 32)).to(torch.int32)  # reinterpret as signed int32


def unpack_rows(p: torch.Tensor) -> torch.Tensor:
    p = p.to(torch.int64) & 0xFFFFFFFF
    parts = [(p >> (BITS * k)) & 0xF for k in range(PACK)]
    return torch.stack(parts, dim=1).reshape(p.shape[0] * PACK, p.shape[1])


def to_gptq(name: str, w: torch.Tensor, clip: str):
    q, s = quantize(w, clip)                       # q [out, in], s [out, in/G]
    base = name[: -len(".weight")]
    out_f = w.shape[0]
    qweight = pack_rows(q.t().contiguous())        # [in/8, out]
    scales = s.t().contiguous().half()             # [in/G, out]
    zeros = torch.full((scales.shape[0], out_f), 7, dtype=torch.int32)  # GPTQ v1: zero 8 stored as 8 - 1
    qzeros = pack_rows(zeros.t().contiguous()).t().contiguous()         # [in/G, out/8]
    deq = ((q.float() - 8) * s.repeat_interleave(GROUP, dim=1))
    rel = ((deq - w.float()).norm() / w.float().norm()).item()
    return {f"{base}.qweight": qweight, f"{base}.scales": scales, f"{base}.qzeros": qzeros}, rel


def dequant_gptq(qweight, scales):
    """Independent read-back of the stored tensors -> W [out, in] (float32)."""
    q = unpack_rows(qweight).float() - 8            # [in, out]
    return (q * scales.float().repeat_interleave(GROUP, dim=0)).t()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=os.environ.get("DRAFTER_SRC"))
    ap.add_argument("--dst", default=os.environ.get("DRAFTER_DST"))
    ap.add_argument("--clip", default=os.environ.get("W4_CLIP", "auto"), help="auto (MSE grid) or a fixed ratio")
    ap.add_argument("--verify", action="store_true", help="re-read the output and compare with the BF16 weights")
    a = ap.parse_args()
    if not a.src or not a.dst:
        ap.error("--src/--dst or DRAFTER_SRC/DRAFTER_DST required")
    if "dflash" not in a.dst.lower():
        print("warning: vLLM picks the DFlash speculator partly by path; use a path or link containing 'dflash'")
    src_st = os.path.join(a.src, "model.safetensors")
    os.makedirs(a.dst, exist_ok=True)
    out, report, n_q = {}, {}, 0
    with safe_open(src_st, "pt") as f:
        meta = f.metadata() or {}
        for name in f.keys():
            t = f.get_tensor(name)
            if is_target(name):
                tensors, rel = to_gptq(name, t, a.clip)
                out.update(tensors)
                report[name] = round(rel, 5)
                n_q += 1
            else:
                out[name] = t.contiguous()
    assert n_q == 7 * 5 or n_q % 7 == 0, n_q
    meta = {**meta, "format": "pt", "octave_cuda": f"W4A16 RTN clip={a.clip} g{GROUP} sym (P6)"}
    save_file(out, os.path.join(a.dst, "model.safetensors"), metadata=meta)

    with open(os.path.join(a.src, "config.json")) as fh:
        cfg = json.load(fh)
    cfg["quantization_config"] = {
        "quant_method": "gptq", "bits": BITS, "group_size": GROUP, "sym": True, "desc_act": False,
        "checkpoint_format": "gptq", "lm_head": False,
        # the fused runtime names too: the drafter builds its quant config itself, so vLLM's loader never hands it
        # the model's packed_modules_mapping and qkv_proj/gate_up_proj would otherwise count as unquantized
        "modules_in_block_to_quantize": [list(TARGETS) + ["self_attn.qkv_proj", "mlp.gate_up_proj"]],
    }
    with open(os.path.join(a.dst, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    for extra in ("README.md",):
        if os.path.exists(os.path.join(a.src, extra)):
            shutil.copy2(os.path.join(a.src, extra), os.path.join(a.dst, extra))

    rels = list(report.values())
    summary = {"quantized_tensors": n_q, "clip": a.clip, "group_size": GROUP,
               "rel_err_mean": round(sum(rels) / len(rels), 5), "rel_err_max": max(rels),
               "bytes_src": os.path.getsize(src_st),
               "bytes_dst": os.path.getsize(os.path.join(a.dst, "model.safetensors")), "per_tensor": report}
    if a.verify:
        worst = 0.0
        with safe_open(src_st, "pt") as f, safe_open(os.path.join(a.dst, "model.safetensors"), "pt") as g:
            for name in report:
                base = name[: -len(".weight")]
                w = f.get_tensor(name).float()
                deq = dequant_gptq(g.get_tensor(f"{base}.qweight"), g.get_tensor(f"{base}.scales"))
                rel = ((deq - w).norm() / w.norm()).item()
                worst = max(worst, abs(rel - report[name]))
                zp = unpack_rows(g.get_tensor(f"{base}.qzeros").t().contiguous())
                assert bool((zp == 7).all()), base
            for name in g.keys():
                if not name.endswith((".qweight", ".scales", ".qzeros")):
                    assert torch.equal(f.get_tensor(name), g.get_tensor(name)), name
        summary["verify_readback_max_rel_diff"] = worst
        assert worst < 1e-4, worst
    with open(os.path.join(a.dst, "w4_report.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_tensor"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
