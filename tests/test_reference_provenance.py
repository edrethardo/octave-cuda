# SPDX-License-Identifier: Apache-2.0
"""reference/rocm_octave.py is upstream vLLM's file plus provenance comment lines only.

Without the provenance block (lines 3-7, the "# Origin ..." comment) the file must be byte-identical to
vllm/v1/attention/ops/rocm_octave.py at commit 16d57e9e7d2d5457a5b29bacac00e422a5ed405c, whose sha256 is pinned
below. If the installed vLLM is that commit, the file is compared with it directly as well.
"""

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference" / "rocm_octave.py"
UPSTREAM_SHA256 = "80ddb40497841b2e8ad70780170d98d0b0a8f93e85f76e6caa44bd6afe7fa7b7"
PIN = "g16d57e9e"


def _stripped() -> bytes:
    lines = REF.read_bytes().splitlines(keepends=True)
    assert lines[3].startswith(b"# Origin: vllm-project/vllm"), "provenance block moved"
    assert all(ln.startswith(b"#") for ln in lines[2:7])
    return b"".join(lines[:2] + lines[7:])


def test_reference_is_upstream_plus_provenance_comments():
    assert hashlib.sha256(_stripped()).hexdigest() == UPSTREAM_SHA256


def test_reference_matches_installed_vllm_at_pin():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        pytest.skip("vLLM not installed")
    from importlib.metadata import version

    if PIN not in version("vllm"):
        pytest.skip(f"installed vLLM {version('vllm')} is not the pinned commit")
    upstream = Path(spec.origin).parent / "v1" / "attention" / "ops" / "rocm_octave.py"
    assert _stripped() == upstream.read_bytes()
