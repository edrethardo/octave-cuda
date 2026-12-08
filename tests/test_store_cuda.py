# SPDX-License-Identifier: Apache-2.0
"""CUDA store vs. the CPU oracle (byte level). Needs an sm_86 GPU; skipped
without CUDA. Optional: OCTAVE_RESULTS_DIR=<dir> writes p1_store_bytes.json."""

import json
import os
from pathlib import Path

import pytest
import torch

from octave_testlib import CACHE_DTYPES, Verdict, classify, fmt_of, oracle_slots
from reference import rocm_octave as ro

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ROOT = Path(__file__).resolve().parent.parent
BLOCK = 16
_SUMMARY: dict = {}


@pytest.fixture(scope="module")
def ops():
    from octave_cuda import build

    return build.load()


@pytest.fixture(scope="module")
def golden():
    return torch.load(ROOT / "tests" / "golden" / "store_v1.pt", weights_only=True)


def _signs():
    return ro.sign_bits(256).cuda()


def _store(ops, key, value, cd, slots, num_blocks, cache=None, fill=0):
    fmt = fmt_of(cd)
    if cache is None:
        cache = torch.full((num_blocks, key.shape[1], BLOCK, fmt.slot_bytes), fill,
                           dtype=torch.uint8, device="cuda")
    sg = _signs()
    ops.octave_cache_store(key.cuda() if not key.is_cuda else key,
                           value.cuda() if not value.is_cuda else value,
                           cache, slots.cuda(), sg, sg, (fmt.kernel_code))
    torch.cuda.synchronize()
    return cache


def _token_slots(cache, slots):
    flat = cache.permute(0, 2, 1, 3).reshape(-1, cache.shape[1], cache.shape[3])
    return flat[slots.cuda()].cpu()


def _paged_slots(t, gen):
    num_blocks = (t + BLOCK - 1) // BLOCK + 3
    perm = torch.randperm(num_blocks * BLOCK, generator=gen)[:t]
    return perm.long(), num_blocks


def _record(key, vd: Verdict):
    _SUMMARY[key] = dict(identisch=vd.identisch, tie=vd.tie, fehler=vd.fehler,
                         tie_codes=vd.tie_codes, total=vd.total)


@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_golden_bytes(ops, golden, cd):
    fmt = fmt_of(cd)
    gen = torch.Generator().manual_seed(7)
    for name, c in golden["cases"].items():
        k, v = c["key"], c["value"]
        slots, nb = _paged_slots(k.shape[0], gen)
        cache = _store(ops, k, v, cd, slots, nb)
        got = _token_slots(cache, slots)
        vd = classify(k, v, fmt, got, c["slots"][cd])
        _record(f"golden/{cd}/{name}", vd)
        assert vd.fehler == 0, (name, vd.details)
        if c["exact"]:
            assert vd.identisch == vd.total, (name, vd)


@pytest.mark.parametrize("cd", CACHE_DTYPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_random_seeds(ops, cd, dtype):
    fmt = fmt_of(cd)
    agg = Verdict()
    for seed in range(4):
        gen = torch.Generator().manual_seed(1000 + seed)
        k = torch.randn(512, 2, 256, generator=gen).to(dtype)
        v = torch.randn(512, 2, 256, generator=gen).to(dtype)
        slots, nb = _paged_slots(512, gen)
        got = _token_slots(_store(ops, k, v, cd, slots, nb), slots)
        vd = classify(k, v, fmt, got, oracle_slots(k, v, fmt))
        assert vd.fehler == 0, (seed, vd.details)
        for f in ("identisch", "tie", "fehler", "tie_codes"):
            setattr(agg, f, getattr(agg, f) + getattr(vd, f))
    _record(f"random/{cd}/{str(dtype).split('.')[-1]}", agg)


@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_padding_slots_untouched_and_full_slot_written(ops, golden, cd):
    c = golden["cases"]["exact_int"]
    t = c["key"].shape[0]
    slots = torch.arange(t, dtype=torch.long) * 3 % (t + 5)
    slots[::4] = -1
    nb = (t + 5) // BLOCK + 1
    cache = _store(ops, c["key"], c["value"], cd, slots, nb, fill=0xAB)
    flat = cache.permute(0, 2, 1, 3).reshape(-1, cache.shape[1], cache.shape[3]).cpu()
    written = torch.zeros(flat.shape[0], dtype=torch.bool)
    written[slots[slots >= 0]] = True
    assert (flat[~written] == 0xAB).all()
    keep = slots >= 0
    assert torch.equal(flat[slots[keep]], c["slots"][cd][keep])  # incl. zero pad bytes


@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_unaligned_cache_and_strided_inputs(ops, golden, cd):
    fmt = fmt_of(cd)
    c = golden["cases"]["exact_int"]
    k, v = c["key"], c["value"]
    t, h, _ = k.shape
    slots = torch.arange(t, dtype=torch.long)
    nb = (t + BLOCK - 1) // BLOCK
    ref = _token_slots(_store(ops, k, v, cd, slots, nb), slots)
    assert torch.equal(ref, c["slots"][cd])
    # Cache starting at an odd byte address, slot stride not a multiple of 4.
    sb = fmt.slot_bytes + 1
    raw = torch.zeros(1 + nb * h * BLOCK * sb, dtype=torch.uint8, device="cuda")
    cache = raw[1:].view(nb, h, BLOCK, sb)[..., : fmt.slot_bytes]
    assert cache.data_ptr() % 4 == 1
    _store(ops, k, v, cd, slots, nb, cache=cache)
    assert torch.equal(_token_slots(cache, slots), ref)
    # fp32 inputs at an odd element offset with stride 2 on the last dim.
    kb = torch.zeros(t, h, 2 * 256 + 1)
    vb = torch.zeros(t, h, 2 * 256 + 1)
    kb[..., 1::2] = k
    vb[..., 1::2] = v
    ks, vs = kb.cuda()[..., 1::2], vb.cuda()[..., 1::2]
    assert ks.stride(-1) == 2 and ks.storage_offset() == 1
    got = _token_slots(_store(ops, ks, vs, cd, slots, nb), slots)
    assert torch.equal(got, ref)
    # Heads-major input (non-contiguous token stride).
    kt = k.transpose(0, 1).contiguous().cuda().transpose(0, 1)
    vt = v.transpose(0, 1).contiguous().cuda().transpose(0, 1)
    got = _token_slots(_store(ops, kt, vt, cd, slots, nb), slots)
    assert torch.equal(got, ref)


def test_lut_probe_all_codes(ops):
    """lut3/lut4 (__byte_perm port of v_perm_b32) for every 4-byte code word."""
    b = torch.arange(16)
    words = (b.view(-1, 1, 1, 1) | b.view(1, -1, 1, 1) << 8 | b.view(1, 1, -1, 1) << 16
             | b.view(1, 1, 1, -1) << 24).flatten()
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    out3 = torch.empty_like(words, device="cuda")
    out4 = torch.empty_like(words, device="cuda")
    ops.octave_lut_probe(words.cuda(), out3, out4)
    o3 = out3.cpu().view(torch.uint8).view(torch.int8).view(-1, 4).long()
    o4 = out4.cpu().view(torch.uint8).view(torch.int8).view(-1, 4).long()
    codes = words.view(torch.uint8).view(-1, 4).long()
    assert torch.equal(o3, torch.tensor(ro.LUT[3])[codes & 7])
    assert torch.equal(o4, torch.tensor(ro.LUT[4])[codes & 15])


def test_rejects_bad_arguments(ops):
    k = torch.randn(2, 1, 256, device="cuda", dtype=torch.float16)
    slots = torch.arange(2, dtype=torch.long, device="cuda")
    sg = _signs()
    bad_slot = torch.zeros(1, 1, BLOCK, 200, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="slot size mismatch"):
        ops.octave_cache_store(k, k, bad_slot, slots, sg, sg, 19)
    cache = torch.zeros(1, 1, BLOCK, 196, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="unknown format"):
        ops.octave_cache_store(k, k, cache, slots, sg, sg, 5)
    with pytest.raises(RuntimeError, match="head_size"):
        ops.octave_cache_store(k[..., :128], k[..., :128], cache, slots, sg, sg, 19)
    with pytest.raises(RuntimeError, match="slot_mapping"):
        ops.octave_cache_store(k, k, cache, slots.int(), sg, sg, 19)


@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_reconstruction_error(ops, cd):
    """Unpack + dequantize the CUDA slots with the oracle: same reconstruction
    as the oracle's own slots, and the expected quantization error."""
    fmt = fmt_of(cd)
    gen = torch.Generator().manual_seed(42)
    k = torch.randn(256, 2, 256, generator=gen)
    v = torch.randn(256, 2, 256, generator=gen)
    slots, nb = _paged_slots(256, gen)
    got = _token_slots(_store(ops, k, v, cd, slots, nb), slots)
    kg, vg = ro.reference_dequantize(got, fmt)
    kr, vr = ro.reference_dequantize(oracle_slots(k, v, fmt), fmt)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
    e = dict(k_vs_oracle=rel(kg, kr), v_vs_oracle=rel(vg, vr), k_vs_input=rel(kg, k), v_vs_input=rel(vg, v))
    _SUMMARY[f"reconstruction/{cd}"] = e
    assert e["k_vs_oracle"] < 1e-2 and e["v_vs_oracle"] < 1e-2
    assert e["k_vs_input"] < 0.2 and e["v_vs_input"] < (0.12 if fmt.v_bits == 4 else 0.22)


def teardown_module(module):
    out = os.environ.get("OCTAVE_RESULTS_DIR")
    if out and _SUMMARY:
        p = Path(out)
        p.mkdir(parents=True, exist_ok=True)
        meta = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)))
        (p / "p1_store_bytes.json").write_text(json.dumps(dict(meta=meta, results=_SUMMARY), indent=1, sort_keys=True))
