# SPDX-License-Identifier: Apache-2.0
"""P4: the CUDA_OCTAVE vLLM backend and the Octave path of the
Qwen4 QSA owner, against the oracle (vllm/v1/attention/ops/rocm_octave.py).

Needs the box venv with patches/0002+0003 applied and a sm_86 GPU. The
extension comes from this repo (VLLM_CUDA_OCTAVE_ROOT). Tolerances fixed
before the run (P2 gate): relative L2 <= 1e-2 and cosine >= 0.999 against
the dequantized oracle.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("VLLM_CUDA_OCTAVE_ROOT", str(Path(__file__).resolve().parent.parent))

vllm = pytest.importorskip("vllm")
import importlib.util  # noqa: E402

if importlib.util.find_spec("vllm.v1.attention.backends.cuda_octave_attn") is None:
    pytest.skip("vLLM without the CUDA_OCTAVE patches (run scripts/apply_cuda_octave_patches.sh)",
                allow_module_level=True)
from vllm.v1.attention.ops import rocm_octave as sq  # noqa: E402

CUDA86 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 6)
gpu = pytest.mark.skipif(not CUDA86, reason="needs an sm_86 GPU")
FMTS = ["octave_k3v3_compact", "octave_k3v3", "octave_k3v4"]
D, HQ, HKV = 256, 16, 2


def _cfg():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(partial_rotary_factor=0.25)
        ),
        attention_config=SimpleNamespace(tq_max_kv_splits_for_cuda_graph=32),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=8),
    )


def _close(got, ref):
    got, ref = got.float().flatten(), ref.float().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=0).item()
    return rel, cos


# ---------------------------------------------------------------- registry


def test_registry_and_guards():
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    cls = AttentionBackendEnum.CUDA_OCTAVE.get_class()
    assert cls.get_name() == "CUDA_OCTAVE"
    assert set(cls.supported_kv_cache_dtypes) == set(FMTS)
    if torch.cuda.is_available():
        assert cls.supports_compute_capability(DeviceCapability(8, 6))
        assert not cls.supports_compute_capability(DeviceCapability(8, 9))
        assert not cls.supports_compute_capability(DeviceCapability(9, 0))
    # ROCm backend untouched: still ROCm-only.
    rocm = AttentionBackendEnum.ROCM_OCTAVE.get_class()
    assert rocm.get_name() == "ROCM_OCTAVE"
    if torch.cuda.is_available():
        assert not rocm.supports_compute_capability(DeviceCapability(8, 6))


@pytest.mark.parametrize("dtype,slot", [(FMTS[0], 196), (FMTS[1], 216), (FMTS[2], 248)])
def test_page_size(dtype, slot):
    from vllm.v1.attention.backends.cuda_octave_attn import CudaOctaveAttentionBackend
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    sq.register_rope_dim(D, 64)
    spec = AttentionSpec(
        block_size=16, num_kv_heads=HKV, head_size=D, dtype=torch.uint8,
        kv_quant_mode=get_kv_quant_mode(dtype),
    )
    assert CudaOctaveAttentionBackend.customize_spec(spec).page_size_bytes == 16 * HKV * slot


@gpu
def test_rejects_wrong_shape(monkeypatch):
    from vllm.v1.attention.backends import cuda_octave_attn as m

    cfg = _cfg()
    cfg.model_config.hf_text_config.partial_rotary_factor = 1.0
    monkeypatch.setattr(m, "get_current_vllm_config", lambda: cfg)
    with pytest.raises(NotImplementedError, match="64 rotary dims"):
        m.CudaOctaveAttentionImpl(HQ, D, D**-0.5, HKV, kv_cache_dtype=FMTS[0])


# ------------------------------------------------------- generic backend


def _impl(monkeypatch, dtype):
    from vllm.v1.attention.backends import cuda_octave_attn as m

    monkeypatch.setattr(m, "get_current_vllm_config", _cfg)
    return m.CudaOctaveAttentionImpl(HQ, D, D**-0.5, HKV, kv_cache_dtype=dtype)


@gpu
@pytest.mark.parametrize("dtype", FMTS)
@pytest.mark.parametrize("q_lens", [(1, 1), (8, 5), (200, 300)], ids=["decode", "verify", "prefill"])
def test_backend_matches_oracle(monkeypatch, dtype, q_lens):
    from vllm.v1.attention.backends.rocm_octave_attn import (
        RocmOctaveMetadata, RocmOctaveMetadataBuilder,
    )

    impl = _impl(monkeypatch, dtype)
    dev, bs = "cuda", 16
    gen = torch.Generator(device="cpu").manual_seed(1724)
    seq_lens = [300, 517]
    nblk = [(s + bs - 1) // bs for s in seq_lens]
    perm = torch.randperm(sum(nblk) + 3, generator=gen).int()
    table = torch.full((2, max(nblk)), -1, dtype=torch.int32)
    table[0, : nblk[0]] = perm[: nblk[0]]
    table[1, : nblk[1]] = perm[nblk[0] : nblk[0] + nblk[1]]
    table = table.to(dev)
    cache = torch.zeros(sum(nblk) + 3, HKV, bs, impl.fmt.slot_bytes, dtype=torch.uint8, device=dev)
    # Write every context token through the backend's store.
    for r, s in enumerate(seq_lens):
        k = torch.randn(s, HKV, D, generator=gen).to(dev, torch.bfloat16)
        v = torch.randn(s, HKV, D, generator=gen).to(dev, torch.bfloat16)
        pos = torch.arange(s, device=dev)
        slots = (table[r, pos // bs].long() * bs + pos % bs).contiguous()
        impl.do_kv_cache_update(None, k, v, cache, slots)
    n = sum(q_lens)
    q = torch.randn(n, HQ * D, generator=gen).to(dev, torch.bfloat16)
    qsl = torch.tensor([0, q_lens[0], n], dtype=torch.int32, device=dev)
    nd = sum(1 for x in q_lens if x == 1)
    md = RocmOctaveMetadata(
        num_actual_tokens=n, max_query_len=max(q_lens), query_start_loc=qsl,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=dev),
        block_table=table, slot_mapping=torch.empty(0, device=dev),
        num_decodes=nd, num_decode_tokens=nd,
        q_to_req=torch.empty(n, dtype=torch.int32, device=dev),
        q_to_klen=torch.empty(n, dtype=torch.int32, device=dev),
    )
    RocmOctaveMetadataBuilder._fill_query_maps(md)
    out = torch.full((n, HQ * D), float("nan"), dtype=torch.bfloat16, device=dev)
    impl.forward(None, q, None, None, cache, md, output=out)
    ref = sq.reference_attention(
        q.view(n, HQ, D), cache, table, md.q_to_req, md.q_to_klen, impl.fmt, impl.scale
    )
    assert torch.isfinite(out).all()
    rel, cos = _close(out.view(n, HQ, D), ref)
    print(f"{dtype} q_lens={q_lens}: rel_l2={rel:.2e} cos={cos:.6f}")
    assert rel <= 1e-2 and cos >= 0.999


# ------------------------------------------------------------ Qwen4 QSA


def _selected_tokens(block_ids, position, topk, cr):
    """Plain-Python qsa_selected_tokens (ops/qsa_indexer.py)."""
    seq_len = max(position + 1, 0)
    visible = seq_len // cr
    expanded = min(visible, topk) * cr
    toks = []
    for c in range(expanded):
        b = block_ids[c // cr]
        if b >= 0:
            toks.append(b * cr + c % cr)
    toks += list(range(visible * cr, seq_len))
    return toks


@gpu
@pytest.mark.parametrize("path", ["sparse_kernel", "torch_debug"])
@pytest.mark.parametrize("layout", ["head_major", "token_major", "hybrid_page"])
@pytest.mark.parametrize("dtype", FMTS)
def test_qsa_octave_attend(monkeypatch, dtype, layout, path):
    """P5: kernel-side selection (octave_decode_sparse, default) and the P4 PyTorch resolution
    (VLLM_CUDA_OCTAVE_QSA_TORCH=1) against the same plain-Python selection + dequantized oracle."""
    import vllm.config as vc
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401  (qsa <-> model import cycle)
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl

    monkeypatch.setattr(vc, "get_current_vllm_config", _cfg)
    monkeypatch.setenv("VLLM_CUDA_OCTAVE_QSA_TORCH", "1" if path == "torch_debug" else "0")
    impl = object.__new__(Qwen4ExpQSAImpl)
    impl.num_heads, impl.head_size, impl.num_kv_heads = HQ, D, HKV
    impl.scale, impl.kv_cache_dtype, impl.is_octave = D**-0.5, dtype, True
    impl._init_octave(None)
    dev, bs, cr, topk = "cuda", 16, 4, 8
    gen = torch.Generator(device="cpu").manual_seed(4)
    seq_lens = [97, 41]
    nblk = [(s + bs - 1) // bs for s in seq_lens]
    total = sum(nblk) + 2
    perm = torch.randperm(total, generator=gen).int()
    table = torch.full((2, max(nblk) + 1), -1, dtype=torch.int32)
    table[0, : nblk[0]] = perm[: nblk[0]]
    table[1, : nblk[1]] = perm[nblk[0] : nblk[0] + nblk[1]]
    table = table.to(dev)
    # Logical [B, H, N, C]; physically head-major (as vLLM allocated it for
    # Qwen4 on the 3090) or token-major [B, N, H, C].
    slot_b = impl.octave_fmt.slot_bytes
    if layout == "head_major":
        cache = torch.zeros(total, HKV, bs, slot_b, dtype=torch.uint8, device=dev)
    elif layout == "token_major":
        cache = torch.zeros(total, bs, HKV, slot_b, dtype=torch.uint8, device=dev).permute(0, 2, 1, 3)
    else:
        # Token-major inside a block whose stride carries extra bytes (as in
        # the hybrid Qwen4 pool: strides (4961280, 196, 392, 1)); block stride
        # not a multiple of the token stride.
        blk = bs * HKV * slot_b + 136
        raw = torch.zeros(total * blk, dtype=torch.uint8, device=dev)
        cache = raw.as_strided((total, HKV, bs, slot_b), (blk, slot_b, HKV * slot_b, 1))
    kv = []
    for r, s in enumerate(seq_lens):
        k = torch.randn(s, HKV * D, generator=gen).to(dev, torch.bfloat16)
        v = torch.randn(s, HKV * D, generator=gen).to(dev, torch.bfloat16)
        pos = torch.arange(s, device=dev)
        slots = (table[r, pos // bs].long() * bs + pos % bs).contiguous()
        impl.do_kv_cache_update(None, k, v, cache, slots)
        kv.append(slots)
    # Rows: req 0 decode at 96 (24 visible groups > topk), req 0 at 30 (7
    # visible < topk, -1 padding), req 1 at 40 with a -1 hole inside the
    # selection, req 1 at 2 (tail only), one padding row, duplicates.
    rows = [(0, 96, [23, 5, 0, 17, 9, 11, 2, 20]), (0, 30, [6, 0, 3, 1, 4, 2, 5, -1]),
            (1, 40, [9, 1, -1, 4, 0, 7, 8, 3]), (1, 2, [-1] * 8), (-1, -1, [-1] * 8),
            (0, 63, [3, 3, 10, 10, 15, 0, 0, 7])]  # duplicates (read as often as selected)
    n = len(rows)
    token_to_req = torch.tensor([r[0] for r in rows], dtype=torch.int32, device=dev)
    positions = torch.tensor([r[1] for r in rows], dtype=torch.int64, device=dev)
    block_ids = torch.tensor([r[2] for r in rows], dtype=torch.int32, device=dev)
    q = torch.randn(n, HQ * D, generator=gen).to(dev, torch.bfloat16)
    gate = torch.randn(n, HQ * D, generator=gen).to(dev, torch.bfloat16)
    out = torch.zeros(n, HQ * D, dtype=torch.bfloat16, device=dev)
    layer = SimpleNamespace(indexer=SimpleNamespace(compress_ratio=cr))
    assert impl._octave_sparse == (path == "sparse_kernel")
    attend = impl._octave_attend_sparse if path == "sparse_kernel" else impl._octave_attend
    attend(layer, q, cache, block_ids, table, token_to_req, positions, out, gate)
    assert torch.isfinite(out).all()
    for i, (req, pos, ids) in enumerate(rows):
        toks = _selected_tokens(ids, pos, topk, cr) if req >= 0 else []
        if not toks:
            assert out[i].abs().max().item() == 0.0, f"row {i} should be empty"
            continue
        slots = kv[req][torch.tensor(toks, device=dev)]
        sel = cache[slots // bs, :, slots % bs]  # (T, Hkv, slot)
        k, v = sq.reference_dequantize(sel, impl.octave_fmt)
        k = k.repeat_interleave(HQ // HKV, 1)
        v = v.repeat_interleave(HQ // HKV, 1)
        s = torch.einsum("hd,thd->ht", q[i].view(HQ, D).float(), k) * impl.scale
        ref = torch.einsum("ht,thd->hd", torch.softmax(s, -1), v)
        ref = ref * torch.sigmoid(gate[i].view(HQ, D).float())
        rel, cos = _close(out[i].view(HQ, D), ref)
        print(f"{dtype} {layout} row {i} ({len(toks)} tokens): rel_l2={rel:.2e} cos={cos:.6f}")
        assert rel <= 1e-2 and cos >= 0.999, f"row {i}"
