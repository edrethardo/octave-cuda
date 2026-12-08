#!/usr/bin/env python3
"""Checks whether the vLLM files touched by patches/* in the venv match the installed wheel.

The reference is the RECORD file of the vllm dist-info (sha256 per file, shipped with the wheel). Files the patches
add (e.g. cuda_octave_attn.py) must not exist in the stock state.

  <venv>/bin/python scripts/check_vllm_stock.py            # all patch files
  ... --allow-dflash2                                        # files of patch 0001 may be patched (DFlash2 arm)
  ... --series                                               # counter-check (P6): the CUDA_OCTAVE series
      0002.. is complete and applied in this repo's version (copies under .octave-cuda-patches identical, every
      touched file differs from the wheel or exists); exit 0 only then.
Output: one line per file (stock|patched|absent|EXTRA) and exit 0 only if everything is stock.
"""
import base64
import glob
import hashlib
import os
import re
import sys
import sysconfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = sysconfig.get_paths()["purelib"]


def patch_files(name):
    files, new = set(), set()
    prev = ""
    for line in open(os.path.join(ROOT, "patches", name)):
        if line.startswith("+++ "):
            f = line.split()[1].removeprefix("b/")
            files.add(f)
            if prev.startswith("--- /dev/null"):
                new.add(f)
        prev = line
    return files, new


def series():
    state = os.path.join(SP, ".octave-cuda-patches")
    record = _record()
    ok = True
    names = sorted(n for n in os.listdir(os.path.join(ROOT, "patches")) if re.match(r"000[2-9]-.*\.patch$", n))
    for pname in names:
        copy = os.path.join(state, pname)
        same = os.path.exists(copy) and open(copy, "rb").read() == open(os.path.join(ROOT, "patches", pname), "rb").read()
        files, new = patch_files(pname)
        applied = all(os.path.exists(os.path.join(SP, f)) if f in new else record.get(f) != _sha(os.path.join(SP, f))
                      for f in files)
        print(f"{pname[:4]} {'applied' if same and applied else 'MISSING'} ({len(files)} files)")
        ok &= same and applied
    extra = sorted(set(os.listdir(state)) - set(names)) if os.path.isdir(state) else []
    for n in extra:
        print(f"{n[:4]} FOREIGN (not in patches/)")
    ok &= not extra
    print("SERIES OK" if ok else "SERIES INCOMPLETE")
    sys.exit(0 if ok else 1)


def _sha(p):
    return base64.urlsafe_b64encode(hashlib.sha256(open(p, "rb").read()).digest()).rstrip(b"=").decode()


def _record():
    rec_path = glob.glob(os.path.join(SP, "vllm-*.dist-info", "RECORD"))[0]
    record = {}
    for line in open(rec_path):
        parts = line.rstrip("\n").rsplit(",", 2)
        if len(parts) == 3 and parts[1].startswith("sha256="):
            record[parts[0]] = parts[1][7:]
    return record


def main():
    if "--series" in sys.argv:
        series()
    allow = "--allow-dflash2" in sys.argv
    rec_path = glob.glob(os.path.join(SP, "vllm-*.dist-info", "RECORD"))[0]
    record = {}
    for line in open(rec_path):
        parts = line.rstrip("\n").rsplit(",", 2)
        if len(parts) == 3 and parts[1].startswith("sha256="):
            record[parts[0]] = parts[1][7:]
    ok = True
    for pname in sorted(os.listdir(os.path.join(ROOT, "patches"))):
        if not re.match(r"000[1-9]-.*\.patch$", pname):
            continue
        files, new = patch_files(pname)
        for f in sorted(files):
            p = os.path.join(SP, f)
            if f in new:
                state = "EXTRA" if os.path.exists(p) else "absent"
            else:
                h = base64.urlsafe_b64encode(hashlib.sha256(open(p, "rb").read()).digest()).rstrip(b"=").decode()
                state = "stock" if record.get(f) == h else "patched"
            bad = state in ("EXTRA", "patched") and not (allow and pname.startswith("0001"))
            ok &= not bad
            print(f"{pname[:4]} {state:7s} {f}")
    print("STOCK" if ok else "NOT STOCK")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
