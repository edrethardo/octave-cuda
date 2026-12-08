# SPDX-License-Identifier: Apache-2.0
"""Writes tests/golden/store_v1.pt: inputs of every case in
octave_testlib.build_cases() and the slots the CPU oracle
(reference/rocm_octave.py) makes from them, for all three cache dtypes.

    python tests/golden/gen_golden.py [--check]

--check regenerates in memory and compares with the stored file instead of
writing it. Deterministic: fixed seeds, CPU only.
"""

import argparse
import hashlib
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

from octave_testlib import CACHE_DTYPES, build_cases, fmt_of, oracle_slots  # noqa: E402

OUT = HERE / "store_v1.pt"


def generate() -> dict:
    torch.manual_seed(0)
    cases = build_cases()
    out = {"version": 1, "torch": str(torch.__version__), "cases": {}}
    for name, c in cases.items():
        entry = {"key": c["key"].contiguous(), "value": c["value"].contiguous(),
                 "exact": c["exact"], "slots": {}}
        for cd in CACHE_DTYPES:
            entry["slots"][cd] = oracle_slots(c["key"], c["value"], fmt_of(cd))
        out["cases"][name] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = generate()
    if args.check:
        old = torch.load(OUT)
        bad = [(n, cd) for n, e in data["cases"].items() for cd in CACHE_DTYPES
               if not torch.equal(e["slots"][cd], old["cases"][n]["slots"][cd])]
        print("golden check:", "OK" if not bad else f"DIFF {bad}")
        sys.exit(1 if bad else 0)
    buf = io.BytesIO()
    torch.save(data, buf)
    OUT.write_bytes(buf.getvalue())
    print(f"{OUT.name}: {len(buf.getvalue())} B, sha256 {hashlib.sha256(buf.getvalue()).hexdigest()}")


if __name__ == "__main__":
    main()
