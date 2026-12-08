# SPDX-License-Identifier: Apache-2.0
"""Sparse QSA decode/verify (P5): `octave_decode_sparse` against the dequantized oracle with the identical
selection.

The selection semantics are those of vLLM's `qsa_selected_tokens` (vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
at the pin): column c < expanded = min(visible, topk) * cr reads token c % cr of compressed block ids[c // cr]
(-1 = none), the columns after it the open group's causal tail. The oracle resolves the selection in plain Python,
copies the selected slots (with repeats for duplicates) into a fresh block-size-1 cache and runs
`reference_attention` on it, so it shares no addressing code with the kernel.

Cases: duplicates, compressed blocks straddling page boundaries (block size not a multiple of cr), contexts shorter
than the budget (ids past the visible count hold garbage that must not be read), -1 holes, q = 1..8 query tokens per
request each with its own selection and position, padding queries, split-KV. Unselected real tokens carry a large V
(LEAK_V) and free slots a poison token, so a wrong gather shows up far above the gate.
"""
import math
import os

import pytest
import torch

from octave_testlib import CACHE_DTYPES, fmt_of
from reference import rocm_octave as ro

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HEAD = 256
SCALE = 1.0 / 16
GATE_REL, GATE_COS = 1e-2, 0.999  # P2 gate (docs/WRITEUP.md), fixed before the run
POISON_V = 1000.0
LEAK_V = 30.0
QUERY_GROUP = int(os.environ.get("OCTAVE_TEST_QUERY_GROUP", "8"))


@pytest.fixture(scope="module")
def ops():
    from octave_cuda import build

    return build.load()


def _signs():
    return ro.sign_bits(HEAD).cuda()


def selected_tokens(ids, position, topk, cr):
    """Plain-Python qsa_selected_tokens: logical tokens of all valid columns, in column order."""
    seq = max(position + 1, 0)
    visible = seq // cr
    expanded = min(visible, topk) * cr
    out = []
    for c in range(topk * cr + cr - 1):
        if c < expanded:
            b = ids[c // cr]
            if b >= 0:
                out.append(b * cr + c % cr)
        elif c - expanded < seq - visible * cr:
            out.append(visible * cr + c - expanded)
    return out


class SparseScenario:
    def __init__(self, ops, cd, lens, q, topk, cr=4, block_size=16, hkv=2, group=8, seed=0, mode="random"):
        self.fmt = fmt_of(cd)
        self.hkv, self.group, self.topk, self.cr, self.bs = hkv, group, topk, cr, block_size
        gen = torch.Generator().manual_seed(seed)
        nb = [math.ceil(n / block_size) for n in lens]
        nphys = sum(nb) + 3
        cache = torch.zeros(nphys, hkv, block_size, self.fmt.slot_bytes, dtype=torch.uint8, device="cuda")
        sg = _signs()
        tot = nphys * block_size
        ops.octave_cache_store(torch.zeros(tot, hkv, HEAD, device="cuda", dtype=torch.float16),
                               torch.full((tot, hkv, HEAD), POISON_V, device="cuda", dtype=torch.float16),
                               cache, torch.arange(tot, device="cuda"), sg, sg, self.fmt.kernel_code)
        perm = torch.randperm(nphys, generator=gen)
        poison_block = int(perm[-1])
        bt = torch.full((len(lens), max(nb) + 2), poison_block, dtype=torch.int32)
        used = 0
        ids, pos, req = [], [], []
        for i, n in enumerate(lens):
            blocks = perm[used:used + nb[i]]
            used += nb[i]
            bt[i, :nb[i]] = blocks.int()
            k = torch.randn(n, hkv, HEAD, generator=gen).half()
            v = (torch.randn(n, hkv, HEAD, generator=gen) * LEAK_V).half()
            p = torch.arange(n)
            slots = blocks[p // block_size].long() * block_size + p % block_size
            ops.octave_cache_store(k.cuda(), v.cuda(), cache, slots.cuda(), sg, sg, self.fmt.kernel_code)
            for j in range(min(q, n)):
                position = n - min(q, n) + j
                visible = (position + 1) // cr
                row = self._row(gen, visible, topk, mode, j)
                ids.append(row)
                pos.append(position)
                req.append(i)
        self.num_real = len(req)
        # padding queries: invalid request, negative request (outputs must be exactly 0)
        for r in (len(lens) + 3, -1):
            ids.append([0] * topk)
            pos.append(5)
            req.append(r)
        self.cache = cache
        self.block_table = bt.cuda()
        self.ids = torch.tensor(ids, dtype=torch.int32, device="cuda")
        self.pos = torch.tensor(pos, dtype=torch.int32, device="cuda")
        self.req = torch.tensor(req, dtype=torch.int32, device="cuda")
        self.ids_list, self.pos_list, self.req_list = ids, pos, req
        torch.cuda.synchronize()

    @staticmethod
    def _row(gen, visible, topk, mode, j):
        n_sel = min(visible, topk)
        if visible == 0:
            sel = []
        elif mode == "dups":  # every selected block repeated (indexer bug or tie), plus valid ones
            base = torch.randint(0, visible, (max(1, n_sel // 2),), generator=gen).tolist()
            sel = (base * 2 + base)[:n_sel]
        elif mode == "shared":  # P6c: neighbouring tokens pick mostly the same blocks (prefill)
            # the n_sel blocks of smallest hash (stable while `visible` grows), 1 + j % 3 of them swapped for random
            # visible blocks (may repeat one already selected), in a per-row random order
            order = sorted(range(visible), key=lambda b: (b * 2654435761) % 4294967296)
            sel = order[:n_sel]
            for h in range(min(n_sel, 1 + j % 3)):
                sel[int(torch.randint(0, n_sel, (1,), generator=gen))] = int(torch.randint(0, visible, (1,), generator=gen))
            sel = [sel[i] for i in torch.randperm(n_sel, generator=gen).tolist()]
        elif mode == "holes":  # -1 inside the valid prefix
            sel = torch.randperm(visible, generator=gen)[:n_sel].tolist()
            for h in range(1 + j % 3, n_sel, 3):
                sel[h] = -1
        else:
            sel = torch.randperm(visible, generator=gen)[:n_sel].tolist()
        # columns past min(visible, topk) are never read: fill them with garbage (huge ids)
        return sel + [10**6 + 7 * c for c in range(topk - len(sel))]

    def query(self, dtype, seed=1):
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(self.req.numel(), self.hkv * self.group, HEAD, generator=gen).to(dtype).cuda()

    def decode(self, ops, query, splits, query_group=None):
        n, hq, _ = query.shape
        out = torch.empty_like(query)
        mid = torch.empty(n, hq, splits, HEAD + 2, device="cuda")
        sg = _signs()
        ops.octave_decode_sparse(out, query, self.cache, self.ids, self.pos, self.req, self.block_table, mid, sg,
                                 sg, SCALE, splits, self.fmt.kernel_code, self.cr,
                                 QUERY_GROUP if query_group is None else query_group)
        torch.cuda.synchronize()
        return out

    def oracle(self, query):
        """Selected slots copied (with repeats) into a block-size-1 cache; reference_attention per query."""
        bt = self.block_table.cpu()
        rows, q_to_req, q_to_klen = [], [], []
        width = self.topk * self.cr + self.cr - 1
        table = torch.zeros(self.num_real, width, dtype=torch.int32)
        for i in range(self.num_real):
            toks = selected_tokens(self.ids_list[i], self.pos_list[i], self.topk, self.cr)
            r = self.req_list[i]
            for c, t in enumerate(toks):
                pb = int(bt[r, t // self.bs])
                table[i, c] = len(rows)
                rows.append((pb, t % self.bs))
            q_to_req.append(i)
            q_to_klen.append(len(toks))
        idx_b = torch.tensor([b for b, _ in rows], device="cuda", dtype=torch.long)
        idx_t = torch.tensor([t for _, t in rows], device="cuda", dtype=torch.long)
        gathered = self.cache[idx_b, :, idx_t].unsqueeze(2).contiguous()  # [n_sel, hkv, 1, slot]
        return ro.reference_attention(query[:self.num_real].float(), gathered, table.cuda(),
                                      torch.tensor(q_to_req, dtype=torch.int32, device="cuda"),
                                      torch.tensor(q_to_klen, dtype=torch.int32, device="cuda"), self.fmt, SCALE)


def _check(sc, out, query):
    r = sc.num_real
    ref = sc.oracle(query).float()
    o = out[:r].float()
    rel = ((o - ref).flatten(0, 1).norm(dim=-1) / ref.flatten(0, 1).norm(dim=-1))
    cos = torch.nn.functional.cosine_similarity(o.flatten(0, 1), ref.flatten(0, 1), dim=-1)
    assert torch.isfinite(out).all()
    pad = out[r:]
    assert bool((pad.view(torch.int16 if pad.element_size() == 2 else torch.int32) == 0).all()), "padding not 0"
    assert rel.max().item() <= GATE_REL, f"rel L2 {rel.max().item():.3e}"
    assert cos.min().item() >= GATE_COS, f"cos {cos.min().item():.6f}"
    return rel.max().item(), cos.min().item()


@pytest.mark.parametrize("cd", CACHE_DTYPES)
@pytest.mark.parametrize("mode", ["random", "dups", "holes"])
@pytest.mark.parametrize("q", [1, 8])
def test_sparse_vs_oracle(ops, cd, mode, q):
    # long requests (selection < visible) and short ones (visible < topk: whole prefix + tail)
    sc = SparseScenario(ops, cd, lens=[700, 37, 263, 5], q=q, topk=32, mode=mode, seed=q)
    query = sc.query(torch.bfloat16)
    for splits in (1, 3):
        _check(sc, sc.decode(ops, query, splits), query)


@pytest.mark.parametrize("q", [1, 2, 3, 5, 8])
def test_query_counts(ops, q):
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[300, 129], q=q, topk=16, seed=10 + q)
    query = sc.query(torch.float16)
    _check(sc, sc.decode(ops, query, 2), query)


@pytest.mark.parametrize("block_size,cr", [(6, 4), (1, 4), (16, 3), (64, 4)])
def test_page_boundaries(ops, block_size, cr):
    """Compressed blocks straddling pages (block size not a multiple of cr) and block size 1."""
    sc = SparseScenario(ops, "octave_k3v4", lens=[211, 90], q=4, topk=24, cr=cr, block_size=block_size, seed=3)
    query = sc.query(torch.bfloat16)
    _check(sc, sc.decode(ops, query, 2), query)


@pytest.mark.parametrize("qg", [1, 4, 8])
def test_query_groups(ops, qg):
    sc = SparseScenario(ops, "octave_k3v3", lens=[500, 77], q=8, topk=40, seed=21)
    query = sc.query(torch.bfloat16)
    _check(sc, sc.decode(ops, query, 2, query_group=qg), query)


@pytest.mark.parametrize("chunk32", ["auto", "0", "1"])
@pytest.mark.parametrize("mode", ["random", "dups", "holes"])
def test_prefill_many_queries(ops, monkeypatch, chunk32, mode):
    """P6 (P6b): prefill shape as vLLM's QSA owner launches it (query group 1, one split, many query tokens
    of several requests, each with its own selection and causal length; selections from 1 to 9 chunks of 32
    tokens, tails at every offset). "auto" takes the 32-token chunk kernel (>= 2 blocks per SM), "0"/"1" force
    the 64-/32-token kernel."""
    if chunk32 == "auto":
        monkeypatch.delenv("OCTAVE_CHUNK32", raising=False)
    else:
        monkeypatch.setenv("OCTAVE_CHUNK32", chunk32)
    monkeypatch.setenv("OCTAVE_QSA_TILE", "0")  # P6c: per-token kernel (the tile kernel: test_prefill_tile)
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[700, 300, 90, 33], q=110, topk=64, mode=mode, seed=31)
    query = sc.query(torch.bfloat16)
    _check(sc, sc.decode(ops, query, 1, query_group=1), query)
    _check(sc, sc.decode(ops, query, 2, query_group=1), query)


@pytest.mark.parametrize("tile", ["auto", "2"])
@pytest.mark.parametrize("mode", ["random", "dups", "holes", "shared"])
def test_prefill_tile(ops, monkeypatch, tile, mode):
    """P6c: two query tokens per block over the union of their selections (prefill launches). Odd token
    counts per request, so tiles straddle request borders (one token of each request; and the last real token next
    to a padding query); every tail offset (positions run over cr boundaries); selections shorter than topk
    (requests 77 and 9 tokens); repeated ids (each repeat attended again), -1 holes, mostly shared selections.
    "auto" must pick the tile kernel for this launch (344 tiles x 2 KV heads >= 2 per SM)."""
    monkeypatch.delenv("OCTAVE_CHUNK32", raising=False)
    if tile == "auto":
        monkeypatch.delenv("OCTAVE_QSA_TILE", raising=False)
    else:
        monkeypatch.setenv("OCTAVE_QSA_TILE", tile)
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[900, 513, 77, 9], q=301, topk=48, mode=mode, seed=57)
    assert sc.num_real % 2 == 0 and 301 % 2 == 1  # 301 + 301 + 77 + 9 = 688 real rows, borders inside tiles
    query = sc.query(torch.bfloat16)
    _check(sc, sc.decode(ops, query, 1, query_group=1), query)
    _check(sc, sc.decode(ops, query, 2, query_group=1), query)


def test_prefill_tile_bitwise_order(ops, monkeypatch):
    """P6c: the tile kernel is a different kernel, not a no-op switch: on mostly shared selections its result
    differs from the per-token kernel in the last bits (other summation order) but both pass the oracle gate."""
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[900, 513], q=301, topk=48, mode="shared", seed=58)
    query = sc.query(torch.bfloat16)
    monkeypatch.setenv("OCTAVE_QSA_TILE", "0")
    a = sc.decode(ops, query, 1, query_group=1)
    monkeypatch.setenv("OCTAVE_QSA_TILE", "2")
    b = sc.decode(ops, query, 1, query_group=1)
    _check(sc, a, query)
    _check(sc, b, query)
    assert not torch.equal(a, b)


@pytest.mark.long
def test_budget_2048(ops):
    """Qwen4 budget: topk 512 compressed blocks x cr 4 = 2048 tokens + tail, contexts above and below it."""
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[6000, 1500], q=2, topk=512, seed=5)
    query = sc.query(torch.bfloat16)
    _check(sc, sc.decode(ops, query, 4), query)


def test_bad_arguments(ops):
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[40], q=1, topk=4, seed=1)
    query = sc.query(torch.bfloat16)
    out = torch.empty_like(query)
    mid = torch.empty(query.shape[0], query.shape[1], 1, HEAD + 2, device="cuda")
    sg = _signs()
    with pytest.raises(RuntimeError, match="block_ids"):
        ops.octave_decode_sparse(out, query, sc.cache, sc.ids.long(), sc.pos, sc.req, sc.block_table, mid, sg, sg,
                                 SCALE, 1, sc.fmt.kernel_code, 4, 8)
    with pytest.raises(RuntimeError, match="compress_ratio"):
        ops.octave_decode_sparse(out, query, sc.cache, sc.ids, sc.pos, sc.req, sc.block_table, mid, sg, sg,
                                 SCALE, 1, sc.fmt.kernel_code, 0, 8)
    with pytest.raises(RuntimeError, match="query_group"):
        ops.octave_decode_sparse(out, query, sc.cache, sc.ids, sc.pos, sc.req, sc.block_table, mid, sg, sg,
                                 SCALE, 1, sc.fmt.kernel_code, 4, 0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("q", [1, 8])
def test_output_gate_fused(ops, dtype, q):
    """P5b: output_gate multiplies by sigmoid(gate) in the merge kernel. Real rows: equal to the ungated
    output (itself checked against the oracle) times sigmoid(gate) in fp32 within one rounding; padding rows stay
    exact 0 even with a NaN gate; the gate may be a strided view (vLLM passes a slice of a wider tensor)."""
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[700, 37], q=q, topk=32, seed=40 + q)
    query = sc.query(dtype)
    n, hq, _ = query.shape
    gen = torch.Generator().manual_seed(7)
    wide = (4 * torch.randn(n, hq, 2 * HEAD, generator=gen)).to(dtype).cuda()
    gate = wide[:, :, 1::2]  # strided view, last-dim stride 2
    gate[sc.num_real:] = float("nan")
    plain = sc.decode(ops, query, 3)
    _check(sc, plain, query)
    out = torch.empty_like(query)
    mid = torch.empty(n, hq, 3, HEAD + 2, device="cuda")
    sg = _signs()
    ops.octave_decode_sparse(out, query, sc.cache, sc.ids, sc.pos, sc.req, sc.block_table, mid, sg, sg, SCALE, 3,
                             sc.fmt.kernel_code, sc.cr, QUERY_GROUP, gate)
    torch.cuda.synchronize()
    r = sc.num_real
    want = plain[:r].float() * torch.sigmoid(gate[:r].float())
    err = (out[:r].float() - want).abs()
    tol = 2 * torch.finfo(dtype).eps * want.abs() + 1e-3 * want.abs().max()
    assert bool((err <= tol).all()), f"max err {err.max().item():.3e}"
    assert torch.isfinite(out[:r]).all()
    pad = out[r:]
    assert bool((pad.view(torch.int16) == 0).all()), "padding not 0 with NaN gate"
    with pytest.raises(RuntimeError, match="output_gate"):
        ops.octave_decode_sparse(out, query, sc.cache, sc.ids, sc.pos, sc.req, sc.block_table, mid, sg, sg, SCALE, 3,
                                 sc.fmt.kernel_code, sc.cr, QUERY_GROUP, gate[:, :1])


def test_positions_int64(ops):
    """P5b: int64 positions (vLLM's dtype) are read directly, bit-identical to the int32 call."""
    sc = SparseScenario(ops, "octave_k3v3_compact", lens=[700, 37], q=3, topk=32, seed=50)
    query = sc.query(torch.bfloat16)
    a = sc.decode(ops, query, 4)
    sc.pos = sc.pos.long()
    b = sc.decode(ops, query, 4)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    _check(sc, b, query)
