# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the P1 store tests: golden cases and the byte classifier.

Byte classifier (fixed before the first GPU run, see docs/WRITEUP.md):
a slot produced by the CUDA store is

* ``identisch``  if all its bytes equal the oracle's;
* ``tie``        if it differs, but every differing code lies on the right
                 side of its codebook midpoints up to a relative tolerance
                 TIE_RTOL (|y - midpoint| <= TIE_RTOL * max(|y|, 1), y in
                 codebook units, recomputed in float64 from the rotated
                 input) and every scale is within one fp16 ulp of the
                 float64 scale for the codes actually stored;
* ``fehler``     otherwise.

The oracle and the kernel only differ in the summation order of the two
block reductions (sum x^2 and sum x * LUT[c]); an fp32 sum of 256 terms in a
different order differs by ~1e-6 relative, far below TIE_RTOL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from reference import rocm_octave as ro

HEAD, ROPE = 256, 64
CACHE_DTYPES = ("octave_k3v3_compact", "octave_k3v3", "octave_k3v4")
TIE_RTOL = 1e-4


def fmt_of(cache_dtype: str) -> ro.OctaveFormat:
    return ro.OctaveFormat.from_cache_dtype(cache_dtype, HEAD, ROPE)


def oracle_slots(key: torch.Tensor, value: torch.Tensor, fmt) -> torch.Tensor:
    return ro.reference_quantize(key.cpu(), value.cpu(), fmt)


# --------------------------------------------------------------------------
# Groups of one slot: (name, byte range of codes, bits, dims of the rotated
# tensor, scale index)
# --------------------------------------------------------------------------
def _groups(fmt):
    d = fmt.head_size
    if fmt.compact:
        yield "k", 0, fmt.off_v, ro.NOPE_BITS, ("k", 0, d), 0
    else:
        yield "k0", 0, fmt.off_k_nope, ro.ROPE_BITS, ("k", 0, 64), 0
        # NoPE blocks are packed together as one 3-bit stream of 192 dims;
        # block b covers dims 64*b .. 64*b+63 of the rotated K.
        yield "kn", fmt.off_k_nope, fmt.off_v, ro.NOPE_BITS, ("k", 64, d), None
    yield "v", fmt.off_v, fmt.off_scales, fmt.v_bits, ("v", 0, d), fmt.num_k_scales


def _rotated(key, value, fmt):
    d = fmt.head_size
    sg = ro.signs(d, "cpu")
    k = ro.rotate(key.cpu(), sg, fmt.k_rotation_block)
    v = ro.rotate(value.cpu(), sg, ro.v_block(d))
    return k.double(), v.double()


def _code_ok(y: torch.Tensor, codes: torch.Tensor, bits: int) -> torch.Tensor:
    lut = torch.tensor(ro.LUT[bits], dtype=torch.float64)
    mid = (lut[1:] + lut[:-1]) / 2
    lo = torch.cat((torch.tensor([-math.inf], dtype=torch.float64), mid))[codes.long()]
    hi = torch.cat((mid, torch.tensor([math.inf], dtype=torch.float64)))[codes.long()]
    tol = TIE_RTOL * y.abs().clamp_min(1.0)
    return (y >= lo - tol) & (y <= hi + tol)


def _scale64(x: torch.Tensor, codes: torch.Tensor, bits: int) -> torch.Tensor:
    lut = torch.tensor(ro.LUT[bits], dtype=torch.float64)
    ss = (x * x).sum(-1)
    dot = (x * lut[codes.long()]).sum(-1)
    return torch.where(dot > 0, ss / dot.clamp_min(1e-30), torch.zeros_like(ss)) * ro.LUT_ONE


def _fp16_ulp(x: torch.Tensor) -> torch.Tensor:
    h = x.abs().to(torch.float16)
    up = (h.view(torch.int16) + 1).view(torch.float16).float()
    return (up - h.float()).abs().double().clamp_min(2.0**-24)


@dataclass
class Verdict:
    identisch: int = 0
    tie: int = 0
    fehler: int = 0
    tie_codes: int = 0
    details: list = field(default_factory=list)

    @property
    def total(self):
        return self.identisch + self.tie + self.fehler


def classify(key, value, fmt, got: torch.Tensor, ref: torch.Tensor) -> Verdict:
    """got/ref: (T, H, slot) uint8 on CPU."""
    got, ref = got.cpu(), ref.cpu()
    assert got.shape == ref.shape
    vd = Verdict()
    same = (got == ref).all(-1)
    vd.identisch = int(same.sum())
    if vd.identisch == same.numel():
        return vd
    k, v = _rotated(key, value, fmt)
    sc_off = fmt.off_scales
    for t, h in (~same).nonzero().tolist():
        g, r = got[t, h], ref[t, h]
        ok = bool((g[fmt.off_scales + 2 * fmt.num_scales:] == r[fmt.off_scales + 2 * fmt.num_scales:]).all())
        scales = g[sc_off: sc_off + 2 * fmt.num_scales].contiguous().view(torch.float16).double()
        ncodes = 0
        for name, b0, b1, bits, (src, d0, d1), sidx in _groups(fmt):
            x = (k if src == "k" else v)[t, h, d0:d1]
            cg = ro._unpack(g[b0:b1], d1 - d0, bits)
            cr = ro._unpack(r[b0:b1], d1 - d0, bits)
            blocks = [(0, d1 - d0, sidx)] if sidx is not None else [
                (64 * j, 64 * (j + 1), 1 + j) for j in range((d1 - d0) // 64)]
            special = not torch.isfinite(x).all() or not torch.isfinite(
                (x.float() ** 2).sum())
            if special:
                # Non-finite inputs or an fp32 overflow of sum x^2: the result
                # does not depend on the summation order -> exact bytes only.
                ok &= bool(torch.equal(g[b0:b1], r[b0:b1]))
                for _, _, si in blocks:
                    ok &= bool(torch.equal(g[sc_off + 2 * si: sc_off + 2 * si + 2],
                                           r[sc_off + 2 * si: sc_off + 2 * si + 2]))
                continue
            for a, b, si in blocks:
                xb = x[a:b]
                rmsb = ((xb * xb).sum() / xb.numel()).sqrt().clamp_min(1e-12)
                y = xb / rmsb * ro.LUT_MULT[bits]
                diff = cg[a:b] != cr[a:b]
                ncodes += int(diff.sum())
                ok &= bool(_code_ok(y, cg[a:b], bits).all())
                s64 = _scale64(xb, cg[a:b], bits)
                ok &= bool((scales[si] - s64).abs() <= _fp16_ulp(s64) + 1e-12)
        if ok:
            vd.tie += 1
            vd.tie_codes += ncodes
        else:
            vd.fehler += 1
            if len(vd.details) < 5:
                vd.details.append((t, h, (g != r).nonzero().flatten()[:16].tolist()))
    return vd


# --------------------------------------------------------------------------
# Golden cases
# --------------------------------------------------------------------------
def _gauss(gen, t, h, scale=1.0):
    return torch.randn(t, h, HEAD, generator=gen) * scale


def build_cases() -> dict[str, dict]:
    """Deterministic inputs. `exact=True`: every reduction is exact in fp32
    (small integers / 2^k), so the summation order cannot matter and the bytes
    must be identical."""
    cases: dict[str, dict] = {}
    t, h = 24, 2

    g = torch.Generator().manual_seed(1)
    # Integers in [-2, 2]: rotated values are multiples of 1/16 (1/8 for the
    # 64-blocks) with small magnitude, all sums exact.
    k = torch.randint(-2, 3, (t, h, HEAD), generator=g).float()
    v = torch.randint(-2, 3, (t, h, HEAD), generator=g).float()
    cases["exact_int"] = dict(key=k, value=v, exact=True)
    # Integers {0, +-1} scaled by powers of two, plus sparse vectors (many ties
    # at exact midpoints, deterministic on both sides).
    k = torch.randint(-1, 2, (t, h, HEAD), generator=g).float() * 2.0 ** torch.randint(-6, 7, (t, h, 1), generator=g).float()
    v = torch.zeros(t, h, HEAD)
    idx = torch.randint(0, HEAD, (t, h, 3), generator=g)
    v.scatter_(-1, idx, torch.tensor([1.0, -2.0, 4.0]).expand(t, h, 3).contiguous())
    cases["exact_pow2_sparse"] = dict(key=k, value=v, exact=True)
    z = torch.zeros(4, h, HEAD)
    cases["zero"] = dict(key=z, value=z.clone(), exact=True)
    one = torch.zeros(4, h, HEAD)
    one[:, :, 0] = 1.0
    one[1, :, 5] = -3.0
    one[2] = 1.0
    cases["one_hot_const"] = dict(key=one, value=one.flip(-1).contiguous(), exact=True)

    for seed in (0, 1, 2):
        g = torch.Generator().manual_seed(100 + seed)
        cases[f"gauss_s{seed}_fp32"] = dict(key=_gauss(g, t, h), value=_gauss(g, t, h), exact=False)
    g = torch.Generator().manual_seed(200)
    cases["gauss_fp16"] = dict(key=_gauss(g, t, h).half(), value=_gauss(g, t, h).half(), exact=False)
    cases["gauss_bf16"] = dict(key=_gauss(g, t, h).bfloat16(), value=_gauss(g, t, h).bfloat16(), exact=False)
    g = torch.Generator().manual_seed(300)
    norms = (10.0 ** torch.linspace(-30, 4, t)).view(t, 1, 1)
    cases["norm_sweep"] = dict(key=_gauss(g, t, h) * norms, value=_gauss(g, t, h) * norms.flip(0), exact=False)
    g = torch.Generator().manual_seed(400)
    k, v = _gauss(g, t, h), _gauss(g, t, h)
    k[:, :, ::37] *= 100.0
    v[:, 0, 7] = 1e4
    k[:8, 1, :] *= 1e-3
    cases["outliers"] = dict(key=k, value=v, exact=False)
    g = torch.Generator().manual_seed(500)
    k, v = _gauss(g, 8, h), _gauss(g, 8, h)
    k[0, 0, 3] = math.nan
    v[1, 0, 9] = math.inf
    k[2, 1, 200] = -math.inf
    v[3, 1, :] = math.nan
    k[4, 0, 0] = math.inf
    k[4, 0, 1] = -math.inf
    k[5, 0, 70] = math.nan  # NoPE block only (block layouts)
    k[6, 1, :] = 1e30       # ss overflows to inf
    v[7, 0, :] = 3e38
    cases["nan_inf"] = dict(key=k, value=v, exact=False)
    g = torch.Generator().manual_seed(600)
    big = _gauss(g, 4, h) * 1e5
    cases["fp16_scale_overflow"] = dict(key=big, value=big.clone(), exact=False)
    return cases
