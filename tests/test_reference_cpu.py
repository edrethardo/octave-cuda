# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the oracle copy, the golden fixtures and the classifier."""

import hashlib
import math
from pathlib import Path

import pytest
import torch

from octave_testlib import CACHE_DTYPES, classify, fmt_of, oracle_slots
from reference import rocm_octave as ro

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden" / "store_v1.pt"
UPSTREAM_SHA256 = "80ddb40497841b2e8ad70780170d98d0b0a8f93e85f76e6caa44bd6afe7fa7b7"


@pytest.fixture(scope="module")
def golden():
    return torch.load(GOLDEN, weights_only=True)


def test_reference_is_upstream_plus_provenance_note():
    lines = (ROOT / "reference" / "rocm_octave.py").read_text().split("\n")
    assert lines[0] == "# SPDX-License-Identifier: Apache-2.0"
    assert "16d57e9e7d2d5457a5b29bacac00e422a5ed405c" in "\n".join(lines[:8])
    body = "\n".join(lines[:2] + lines[7:])
    assert hashlib.sha256(body.encode()).hexdigest() == UPSTREAM_SHA256


@pytest.mark.parametrize("cd,slot", [("octave_k3v3_compact", 196), ("octave_k3v3", 216), ("octave_k3v4", 248)])
def test_slot_bytes(cd, slot):
    assert fmt_of(cd).slot_bytes == slot


def test_golden_is_small():
    assert GOLDEN.stat().st_size < 5 * 2**20


@pytest.mark.parametrize("cd", CACHE_DTYPES)
def test_oracle_reproduces_golden(golden, cd):
    fmt = fmt_of(cd)
    for name, c in golden["cases"].items():
        now = oracle_slots(c["key"], c["value"], fmt)
        if c["exact"] or golden["torch"] == str(torch.__version__):
            assert torch.equal(now, c["slots"][cd]), name
        else:  # other torch build: summation order may differ
            vd = classify(c["key"], c["value"], fmt, now, c["slots"][cd])
            assert vd.fehler == 0, (name, vd.details)


def test_exact_cases_have_exact_reductions(golden):
    """For exact=True the fp32 reductions equal the float64 ones, so no
    summation order can change a byte."""
    sg = ro.signs(256, "cpu")
    for name, c in golden["cases"].items():
        if not c["exact"]:
            continue
        for x, block in ((c["key"], 256), (c["key"], 64), (c["value"], 256)):
            r = ro.rotate(x, sg, block).view(*x.shape[:-1], -1, block)
            assert torch.equal(r.double(), ro.rotate(x.double(), sg.double(), block).view_as(r)), name
            ss32 = (r * r).sum(-1)
            ss64 = (r.double() ** 2).sum(-1)
            assert torch.equal(ss32.double(), ss64), name


def test_golden_covers_all_codes(golden):
    seen = {3: set(), 4: set()}
    for c in golden["cases"].values():
        for cd in CACHE_DTYPES:
            fmt, s = fmt_of(cd), c["slots"][cd]
            v = ro._unpack(s[..., fmt.off_v:fmt.off_scales], 256, fmt.v_bits)
            seen[fmt.v_bits] |= set(v.unique().tolist())
            if not fmt.compact:
                kr = ro._unpack(s[..., :fmt.off_k_nope], 64, 4)
                seen[4] |= set(kr.unique().tolist())
    assert seen[3] == set(range(8)) and seen[4] == set(range(16))


@pytest.mark.parametrize("bits", [3, 4])
def test_pack_unpack_roundtrip_all_codes(bits):
    n = 256
    codes = (torch.arange(n) * 5 + 3) % (1 << bits)
    codes = codes.view(1, n).to(torch.uint8)
    assert set(codes.flatten().tolist()) == set(range(1 << bits))
    packed = ro._pack(codes, bits)
    assert packed.shape[-1] == n * bits // 8
    assert torch.equal(ro._unpack(packed, n, bits), codes.long())


def test_special_value_semantics():
    """Documents the oracle's semantics the CUDA store must reproduce."""
    fmt = fmt_of("octave_k3v3_compact")
    d = 256
    z = torch.zeros(1, 1, d)
    s = oracle_slots(z, z, fmt)
    k = ro._unpack(s[..., :fmt.off_v], d, 3)
    assert (k == 3).all()  # bucketize(0) = index of the 0 midpoint
    assert (s[..., fmt.off_scales:] == 0).all()  # scale 0
    nan = torch.full((1, 1, d), math.nan)
    s = oracle_slots(nan, nan, fmt)
    k = ro._unpack(s[..., :fmt.off_v], d, 3)
    assert (k == 7).all()  # bucketize(NaN) = top code
    assert (s[..., fmt.off_scales:] == 0).all()  # dot > 0 is False -> 0
    one_inf = torch.zeros(1, 1, d)
    one_inf[0, 0, 0] = math.inf
    s = oracle_slots(one_inf, one_inf, fmt)
    sc = s[..., fmt.off_scales:fmt.off_scales + 4].contiguous().view(torch.float16)
    assert (sc == 0).all()  # inf/inf = NaN in the dot product -> scale 0


def test_classifier_is_not_vacuous(golden):
    fmt = fmt_of("octave_k3v3_compact")
    c = golden["cases"]["gauss_s0_fp32"]
    ref = c["slots"]["octave_k3v3_compact"]
    vd = classify(c["key"], c["value"], fmt, ref.clone(), ref)
    assert vd.identisch == vd.total and vd.fehler == 0
    bad = ref.clone()
    bad[0, 0, 0] ^= 0x03  # flips two codes by 1-3 steps, far from any tie
    vd = classify(c["key"], c["value"], fmt, bad, ref)
    assert vd.fehler == 1
    bad = ref.clone()
    bad[1, 1, fmt.off_scales] ^= 0x04  # scale off by 4 fp16 ulp
    vd = classify(c["key"], c["value"], fmt, bad, ref)
    assert vd.fehler == 1
    bad = ref.clone()
    bad[2, 0, fmt.off_scales + 2] ^= 0x01  # V scale off by one ulp: allowed
    vd = classify(c["key"], c["value"], fmt, bad, ref)
    assert vd.tie + vd.fehler == 1
