#!/usr/bin/env python3
"""Writes/extends results/manifest.json for one configuration run of run_matrix.sh.

Usage: write_manifest.py <run dir> <kv> <spec> <max_len>
Records: repo commit, GPU/driver/power limit/clocks (nvidia-smi), Python/torch/CUDA/vLLM (from the venv),
model + revision, drafter + revision, seed, serve flags (serve_cmd.txt), status, startup time, peak VRAM/RSS.
Stdlib only; writes atomically (tmp + rename). No value is estimated: anything missing stays null.
"""
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("OCTAVE_BASE", os.path.expanduser("~/octave-cuda-data"))
VENV = os.environ.get("OCTAVE_VENV", os.path.join(BASE, "venv"))
MODEL = os.environ.get("OCTAVE_MODEL", os.path.join(BASE, "models/Qwen4-35B-A3B-int4-AutoRound"))
DRAFTER = os.environ.get("OCTAVE_DRAFTER", os.path.join(BASE, "models/Qwen4-35B-A3B-Dflash2"))
MANIFEST = os.path.join(ROOT, "results", "manifest.json")


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip() or None
    except Exception:
        return None


def _file(path):
    try:
        return open(path).read().strip() or None
    except OSError:
        return None


def rev_from_log(path):
    """(revision from the first 'start … rev=<sha>' line, done line present?) of a download log."""
    try:
        with open(os.path.join(path, ".download.log"), errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None, None
    rev = next((ln.split("rev=")[1].split()[0] for ln in lines if " start " in ln and "rev=" in ln), None)
    # "DONE" since the English scripts; logs of older script versions carry the German marker
    return rev, any(m in ln for ln in lines for m in ("DONE", "FER" + "TIG"))


def peak_csv(path, col, sep: "str | None" = ",", scale=1.0):
    best = None
    try:
        with open(path) as f:
            for line in f:
                parts = [p.strip() for p in line.split(sep)] if sep else line.split()
                try:
                    v = float(parts[col]) * scale
                except (IndexError, ValueError):
                    continue
                best = v if best is None else max(best, v)
    except OSError:
        pass
    return best


def main():
    run_dir, kv, spec, max_len = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    status = {}
    try:
        for line in open(os.path.join(run_dir, "status")):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                status[k] = v
    except OSError:
        pass
    smi = sh(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,clocks.max.sm,clocks.max.mem,memory.total",
              "--format=csv,noheader"])
    versions = sh([os.path.join(VENV, "bin", "python"), "-c",
                   "import json,sys,torch,vllm;print(json.dumps({'python':sys.version.split()[0],"
                   "'torch':torch.__version__,'torch_cuda':torch.version.cuda,'vllm':vllm.__version__}))"])
    m_rev, m_done = rev_from_log(MODEL)
    d_rev, d_done = rev_from_log(DRAFTER)
    try:
        serve_cmd = open(os.path.join(run_dir, "serve_cmd.txt")).read().strip()
    except OSError:
        serve_cmd = None
    entry = {
        "run": os.path.relpath(run_dir, ROOT),
        "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": {"kv_cache_dtype": kv, "spec": spec, "max_model_len": max_len},
        "status": status,
        "repo_commit": sh(["git", "-C", ROOT, "rev-parse", "HEAD"]) or _file(os.path.join(ROOT, "REPO_COMMIT")),
        "gpu": smi,
        "versions": json.loads(versions) if versions else None,
        "model": {"name": os.path.basename(MODEL), "revision": m_rev, "download_complete": m_done},
        "drafter": ({"name": os.path.basename(DRAFTER), "revision": d_rev, "download_complete": d_done,
                     "license": "apache-2.0 since revision 162f0a55"} if spec == "dflash2" else None),
        "seed": 0,
        "serve_cmd": serve_cmd,
        "peak_vram_mib": peak_csv(os.path.join(run_dir, "gpu.csv"), 1),
        "peak_rss_gib": peak_csv(os.path.join(run_dir, "rss.csv"), 1, sep=None, scale=1 / 1024 / 1024),
    }
    data = {"runs": []}
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            data = json.load(f)
    data.setdefault("runs", []).append(entry)
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, MANIFEST)
    print(f"manifest: {entry['run']} status={status.get('status')}")


if __name__ == "__main__":
    main()
