# SPDX-License-Identifier: Apache-2.0
"""P2 decode / multi-token verify (q = 1..8) vs. the dequantized oracle. Needs an sm_86 GPU; skipped without
CUDA. Gate and poison construction: docs/WRITEUP.md (fixed before the first GPU run).

Optional: OCTAVE_RESULTS_DIR=<dir> writes p2_decode.json (per case: max row rel. L2 / min cosine vs. the
oracle, and the same vs. fp32 attention over the unquantized fp16 K/V, reported only).
"""

import json
import math
import os
from pathlib import Path

import pytest
import torch

from octave_testlib import CACHE_DTYPES, fmt_of
from reference import rocm_octave as ro

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HEAD = 256
SCALE = 1.0 / 16  # 1 / sqrt(head_size)
GATE_REL, GATE_COS = 1e-2, 0.999  # docs/WRITEUP.md, not to be loosened
POISON_V = 1000.0
DRAFT_V = 50.0  # V scale of the last q tokens of each request (leak detector, see docs)
# Kernel under test: >= 1 = tensor-core kernel (P3, default 8), 0 = P2 reference kernel. The whole module runs
# once per kernel (the P3 GPU test step).
QUERY_GROUP = int(os.environ.get("OCTAVE_TEST_QUERY_GROUP", "8"))
_SUMMARY: dict = {}


@pytest.fixture(scope="module")
def ops():
    from octave_cuda import build

    return build.load()


def _signs():
    return ro.sign_bits(HEAD).cuda()


class Scenario:
    """Requests in a paged cache: every slot not holding a real token holds a poison token (K = 0, V = 1000);
    block-table entries past a request's last block point to a poison-only block."""

    def __init__(self, ops, cd, lens, q, block_size=16, hkv=2, group=8, seed=0, spare=3, cache=None,
                 same_k=None):
        self.fmt = fmt_of(cd)
        self.lens, self.q, self.bs, self.hkv, self.group = lens, q, block_size, hkv, group
        gen = torch.Generator().manual_seed(seed)
        nb = [math.ceil(n / block_size) for n in lens]
        nphys = sum(nb) + spare
        if cache is None:
            cache = torch.zeros(nphys, hkv, block_size, self.fmt.slot_bytes, dtype=torch.uint8, device="cuda")
        assert cache.shape[0] >= nphys
        self.cache = cache
        nphys = cache.shape[0]
        sg = _signs()
        # poison everywhere first
        tot = nphys * block_size
        pk = torch.zeros(tot, hkv, HEAD, device="cuda", dtype=torch.float16)
        pv = torch.full((tot, hkv, HEAD), POISON_V, device="cuda", dtype=torch.float16)
        ops.octave_cache_store(pk, pv, cache, torch.arange(tot, device="cuda"), sg, sg, self.fmt.kernel_code)
        perm = torch.randperm(nphys, generator=gen)
        poison_block = int(perm[-1])  # never assigned to a request
        max_blocks = max(nb) + 2
        self.block_table = torch.full((len(lens), max_blocks), poison_block, dtype=torch.int32)
        self.k, self.v = [], []
        used = 0
        for i, n in enumerate(lens):
            blocks = perm[used:used + nb[i]]
            used += nb[i]
            self.block_table[i, :nb[i]] = blocks.int()
            k = torch.randn(n, hkv, HEAD, generator=gen).half()
            if same_k is not None:  # every token gets the same key
                k = same_k.half().expand(n, hkv, HEAD).clone()
            v = torch.randn(n, hkv, HEAD, generator=gen)
            v[max(0, n - q):] *= DRAFT_V
            v = v.half()
            pos = torch.arange(n)
            slots = blocks[pos // block_size].long() * block_size + pos % block_size
            ops.octave_cache_store(k.cuda(), v.cuda(), cache, slots.cuda(), sg, sg, self.fmt.kernel_code)
            self.k.append(k)
            self.v.append(v)
        self.block_table = self.block_table.cuda()
        q_to_req, q_to_klen = [], []
        for i, n in enumerate(lens):
            nq = min(q, n)
            for j in range(nq):
                q_to_req.append(i)
                q_to_klen.append(n - nq + 1 + j)
        self.num_real = len(q_to_req)
        # padding queries: invalid request with a nonzero klen, valid request with klen 0, negative request
        q_to_req += [len(lens) + 3, 0, -1]
        q_to_klen += [5, 0, 7]
        self.q_to_req = torch.tensor(q_to_req, dtype=torch.int32, device="cuda")
        self.q_to_klen = torch.tensor(q_to_klen, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()

    def query(self, dtype, seed=1, scale=1.0):
        gen = torch.Generator().manual_seed(seed)
        n = self.q_to_req.numel()
        return (torch.randn(n, self.hkv * self.group, HEAD, generator=gen) * scale).to(dtype).cuda()

    def decode(self, ops, query, splits, out=None, qint8=False, query_group=None):
        n, hq, _ = query.shape
        out = torch.empty_like(query) if out is None else out
        mid = torch.empty(n, hq, splits, HEAD + 2, device="cuda")
        sg = _signs()
        ops.octave_decode(out, query, self.cache, self.block_table, self.q_to_req, self.q_to_klen, mid, sg, sg,
                          SCALE, splits, self.fmt.kernel_code, qint8,
                          QUERY_GROUP if query_group is None else query_group)
        torch.cuda.synchronize()
        return out

    def oracle(self, query):
        r = self.num_real
        return ro.reference_attention(query[:r].float(), self.cache, self.block_table, self.q_to_req[:r],
                                      self.q_to_klen[:r], self.fmt, SCALE)

    def fp16_attention(self, query):
        out = torch.zeros(self.num_real, self.hkv, self.group, HEAD, device="cuda")
        for i in range(self.num_real):
            req, kl = int(self.q_to_req[i]), int(self.q_to_klen[i])
            k = self.k[req][:kl].cuda().float()
            v = self.v[req][:kl].cuda().float()
            qq = query[i].float().view(self.hkv, self.group, HEAD)
            s = torch.einsum("kgd,tkd->kgt", qq, k) * SCALE
            out[i] = torch.einsum("kgt,tkd->kgd", torch.softmax(s, -1), v)
        return out.flatten(1, 2)


def _row_metrics(out, ref):
    o, r = out.float().flatten(0, 1), ref.float().flatten(0, 1)
    rel = (o - r).norm(dim=-1) / r.norm(dim=-1)
    cos = torch.nn.functional.cosine_similarity(o, r, dim=-1)
    return rel, cos


def _check(name, sc, out, query, gate=True):
    r = sc.num_real
    ref = sc.oracle(query)
    rel, cos = _row_metrics(out[:r], ref)
    f_rel, f_cos = _row_metrics(out[:r], sc.fp16_attention(query))
    pad = out[r:]
    pad_bits_zero = bool((pad.view(torch.int16 if pad.element_size() == 2 else torch.int32) == 0).all())
    _SUMMARY[name] = dict(rows=int(rel.numel()), max_rel_l2=rel.max().item(), min_cos=cos.min().item(),
                          fp16_max_rel_l2=f_rel.max().item(), fp16_min_cos=f_cos.min().item(),
                          fp16_mean_rel_l2=f_rel.mean().item(), padding_rows_bit_zero=pad_bits_zero)
    assert torch.isfinite(out).all(), name
    assert pad_bits_zero, f"{name}: padding rows not exactly 0"
    if not gate:
        return rel.max().item(), cos.min().item()
    assert rel.max().item() <= GATE_REL, f"{name}: max row rel L2 {rel.max().item():.3e}"
    assert cos.min().item() >= GATE_COS, f"{name}: min row cos {cos.min().item():.6f}"


MASK_LENS = [1, 15, 16, 17, 31, 33, 100, 257]


@pytest.mark.parametrize("splits", [1, 3, 37])
@pytest.mark.parametrize("q", [1, 2, 4, 8])
@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_masks_pages_splits(ops, cd, q, splits):
    sc = Scenario(ops, cd, MASK_LENS, q, seed=10 + q)
    query = sc.query(torch.float16, seed=q)
    _check(f"mask/{cd}/q{q}/s{splits}", sc, sc.decode(ops, query, splits), query)


@pytest.mark.parametrize("qg", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_query_groups(ops, cd, qg):
    # groups that cut requests in odd places (segments), q = 8 and q = 3 requests mixed
    sc = Scenario(ops, cd, MASK_LENS + [3, 40], 8, seed=70 + qg)
    query = sc.query(torch.float16, seed=qg)
    _check(f"qg/{cd}/qg{qg}", sc, sc.decode(ops, query, 3, query_group=qg), query)


@pytest.mark.parametrize("splits", [1, 37])
@pytest.mark.parametrize("q", [1, 8])
@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_qint8_dp4a(ops, cd, q, splits):
    """int8 query + __dp4a/__byte_perm, reported under q8/. Finite output and exact-zero padding are asserted;
    the 1e-2 gate is checked but a miss is an expected failure (xfail with the numbers): measured 1.4-2.0e-2
    on the first GPU run, so the variant stays opt-in (docs/WRITEUP.md). The gate is not loosened."""
    sc = Scenario(ops, cd, MASK_LENS + [4097], q, seed=20 + q)
    query = sc.query(torch.float16, seed=q)
    _q8_verdict(_check(f"q8/{cd}/q{q}/s{splits}", sc, sc.decode(ops, query, splits, qint8=True), query, gate=False))


def test_qint8_sharp(ops):
    sc = Scenario(ops, "octave_k3v3", [50, 500], 8, seed=9)
    query = sc.query(torch.float16, seed=10, scale=4.0)
    _q8_verdict(_check("q8/sharp", sc, sc.decode(ops, query, 3, qint8=True), query, gate=False))


def _q8_verdict(m):
    rel, cos = m
    if rel > GATE_REL or cos < GATE_COS:
        pytest.xfail(f"int8 query misses the P2 gate: max row rel L2 {rel:.3e}, min cos {cos:.6f}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_dtypes(ops, cd, dtype):
    sc = Scenario(ops, cd, [7, 64, 200], 8, seed=3)
    query = sc.query(dtype, seed=4)
    _check(f"dtype/{cd}/{str(dtype)[6:]}", sc, sc.decode(ops, query, 5), query)


@pytest.mark.parametrize("block_size", [1, 32, 64])
def test_block_sizes(ops, block_size):
    lens = [1, block_size - 1 or 1, block_size, block_size + 1, 2 * block_size + 1, 300]
    sc = Scenario(ops, "octave_k3v3_compact", lens, 8, block_size=block_size, seed=5)
    query = sc.query(torch.float16, seed=6)
    _check(f"block_size/{block_size}", sc, sc.decode(ops, query, 4), query)


@pytest.mark.parametrize("hkv,group", [(1, 1), (4, 2), (2, 4), (1, 8)])
def test_gqa_groups(ops, hkv, group):
    sc = Scenario(ops, "octave_k3v4", [9, 130], 4, hkv=hkv, group=group, seed=7)
    query = sc.query(torch.float16, seed=8)
    _check(f"gqa/{hkv}x{group}", sc, sc.decode(ops, query, 2), query)


def test_very_negative_logits(ops):
    """All scores equal and ~-256 (log2 domain ~-369): exp2 of the raw score underflows, so the result
    (mean of V) is only right if every split and the merge subtract their running max. Empty splits
    (37 splits, 17 tokens) must not inject m = 0 into the merge."""
    gen = torch.Generator().manual_seed(18)
    k0 = torch.randn(HEAD, generator=gen)
    sc = Scenario(ops, "octave_k3v3_compact", [17, 100], 4, seed=19, same_k=k0)
    query = (-16.0 * k0).half().cuda().expand(sc.q_to_req.numel(), 16, HEAD).contiguous()
    _check("very_negative", sc, sc.decode(ops, query, 37), query)


def test_sharp_softmax(ops):
    """Query 4x larger: logits ~N(0, 16), nearly one-hot rows."""
    sc = Scenario(ops, "octave_k3v3", [50, 500], 8, seed=9)
    query = sc.query(torch.float16, seed=10, scale=4.0)
    _check("sharp", sc, sc.decode(ops, query, 3), query)


@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_long_32k(ops, cd):
    sc = Scenario(ops, cd, [4097, 32768], 8, seed=11)
    query = sc.query(torch.float16, seed=12)
    _check(f"len32k/{cd}", sc, sc.decode(ops, query, 37), query)


@pytest.mark.long
def test_128k_split_kv(ops):
    sc = Scenario(ops, "octave_k3v3_compact", [131072], 8, seed=13, spare=1)
    query = sc.query(torch.float16, seed=14)
    _check("len128k/octave_k3v3_compact/s64", sc, sc.decode(ops, query, 64), query)


def test_unaligned_cache_and_strided_query(ops):
    """Cache slots at an odd base address with stride 197; query and out as strided views."""
    fmt = fmt_of("octave_k3v3_compact")
    lens, bs, nphys = [40, 70], 16, 12
    raw = torch.zeros(nphys * 2 * bs * 197 + 1, dtype=torch.uint8, device="cuda")
    cache = raw[1:].view(nphys, 2, bs, 197)[..., : fmt.slot_bytes]
    sc = Scenario(ops, "octave_k3v3_compact", lens, 8, block_size=bs, cache=cache, seed=15)
    big = sc.query(torch.float16, seed=16).repeat(1, 2, 1)  # (n, 32, 256)
    query = big[:, ::2]  # stride over heads
    out = torch.zeros_like(big)[:, 1::2]
    sc.decode(ops, query, 3, out=out)
    _check("unaligned_strided", sc, out, query)


def test_zero_queries_and_bad_arguments(ops):
    sc = Scenario(ops, "octave_k3v3_compact", [20], 1, seed=17)
    sg = _signs()
    q0 = torch.empty(0, 16, HEAD, device="cuda", dtype=torch.float16)
    i0 = torch.empty(0, dtype=torch.int32, device="cuda")
    ops.octave_decode(torch.empty_like(q0), q0, sc.cache, sc.block_table, i0, i0,
                      torch.empty(0, 16, 1, HEAD + 2, device="cuda"), sg, sg, SCALE, 1, 19)
    query = sc.query(torch.float16)
    n = query.shape[0]
    mid = torch.empty(n, 16, 2, HEAD + 2, device="cuda")
    good = dict(out=torch.empty_like(query), query=query, cache=sc.cache, block_table=sc.block_table,
                q_to_req=sc.q_to_req, q_to_klen=sc.q_to_klen, mid_o=mid, k_signs=sg, v_signs=sg)

    def call(fmt=19, splits=2, **kw):
        a = {**good, **kw}
        ops.octave_decode(a["out"], a["query"], a["cache"], a["block_table"], a["q_to_req"], a["q_to_klen"],
                          a["mid_o"], a["k_signs"], a["v_signs"], SCALE, splits, fmt)

    call()
    bad = [dict(fmt=3), dict(splits=3), dict(splits=0), dict(splits=1025),
           dict(out=torch.zeros(query.shape, device="cuda")), dict(block_table=sc.block_table.long()),
           dict(q_to_klen=sc.q_to_klen[:-1]), dict(q_to_req=sc.q_to_req.long()),
           dict(mid_o=mid[..., : HEAD + 1]), dict(query=query[:, :12]), dict(out=torch.empty_like(query)[:, :12]),
           dict(k_signs=sg[:4]), dict(cache=sc.cache.cpu())]
    for kw in bad:
        with pytest.raises(RuntimeError):
            call(**kw)


def teardown_module(module):
    out = os.environ.get("OCTAVE_RESULTS_DIR")
    if out and _SUMMARY:
        p = Path(out)
        p.mkdir(parents=True, exist_ok=True)
        meta = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    gate=dict(max_row_rel_l2=GATE_REL, min_row_cos=GATE_COS))
        (p / "p2_decode.json").write_text(json.dumps(dict(meta=meta, results=_SUMMARY), indent=1, sort_keys=True))
