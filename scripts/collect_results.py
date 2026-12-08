#!/usr/bin/env python3
"""Summarises the bench JSONs of one run_matrix run as CSV (stdout).

Usage: collect_results.py <results/raw/RUN_ID>  > summary.csv
One row per (configuration, prompt set, repetition); warm-up runs are left out.
Columns: run, kv, spec, max_len, set, rep, status, output_tok_s, mean_ttft_ms, median_tpot_ms,
mean_e2el_ms, completed, acceptance_length, kv_pool_tokens, startup_s, available_kv_gib,
indexer_cache_gib, log_acceptance_length.
The KV pool size is read from server.log ("KV cache size: N tokens"); if it is missing, the cell stays empty.
indexer_cache_gib: the log does not report the QSA indexer cache separately; computed as pool tokens x
INDEXER_BYTES_PER_TOKEN (compressed bf16 key: indexer_head_dim 128 x 2 B / compress_ratio 4 x 10 QSA layers
= 640 B/token; the raw ring has a fixed size per request and is neglected).
prefill_tok_s (P6, set prefill): input tokens per request / mean TTFT.
log_acceptance_length: mean of all "Mean acceptance length" lines in server.log (SpecDecoding metrics).
"""
import csv
import glob
import json
import os
import re
import sys

COLS = ["run", "kv", "spec", "max_len", "set", "rep", "status", "output_tok_s", "mean_ttft_ms",
        "median_tpot_ms", "mean_e2el_ms", "completed", "acceptance_length", "kv_pool_tokens", "startup_s",
        "available_kv_gib", "indexer_cache_gib", "log_acceptance_length", "total_input_tokens", "prefill_tok_s"]
INDEXER_BYTES_PER_TOKEN = 128 * 2 // 4 * 10


def log_values(log):
    try:
        text = open(log, errors="replace").read()
    except OSError:
        return {}
    out = {}
    m = re.findall(r"Available KV cache memory:\s*([\d.]+)\s*GiB", text)
    if m:
        out["available_kv_gib"] = m[-1]
    acc = [float(x) for x in re.findall(r"Mean acceptance length:\s*([\d.]+)", text)]
    if acc:
        out["log_acceptance_length"] = f"{sum(acc) / len(acc):.3f}"
    return out


def kv_pool(log):
    try:
        text = open(log, errors="replace").read()
    except OSError:
        return ""
    m = re.findall(r"KV cache size:\s*([\d,]+)\s*tokens", text)
    return m[-1].replace(",", "") if m else ""


def status_of(d):
    st = {}
    try:
        for line in open(os.path.join(d, "status")):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                st[k] = v
    except OSError:
        pass
    return st


def main():
    out = csv.DictWriter(sys.stdout, fieldnames=COLS)
    out.writeheader()
    for d in sorted(glob.glob(os.path.join(sys.argv[1], "*_*_*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        _, kv, spec, max_len = name.split("_", 1)[0], *name.split("_", 1)[1].rsplit("_", 2)
        st = status_of(d)
        base = {"run": name, "kv": kv, "spec": spec, "max_len": max_len, "status": st.get("status", ""),
                "kv_pool_tokens": kv_pool(os.path.join(d, "server.log")), "startup_s": st.get("startup_s", "")}
        base |= log_values(os.path.join(d, "server.log"))
        if base["kv_pool_tokens"]:
            base["indexer_cache_gib"] = f"{int(base['kv_pool_tokens']) * INDEXER_BYTES_PER_TOKEN / 2**30:.3f}"
        files = sorted(glob.glob(os.path.join(d, "bench_*_r*.json")))
        if not files:
            out.writerow(base)
            continue
        for f in files:
            parts = os.path.basename(f)[:-5].split("_")
            pset, rep = parts[1], "_".join(parts[2:])  # P8: bench_<set>_c<c>_r<n>.json -> rep "c<c>_r<n>"
            r = json.load(open(f))
            acc = next((r[k] for k in r if "accept" in k.lower() and "length" in k.lower()), "")
            out.writerow(base | {
                "set": pset, "rep": rep, "output_tok_s": r.get("output_throughput", ""),
                "mean_ttft_ms": r.get("mean_ttft_ms", ""), "median_tpot_ms": r.get("median_tpot_ms", ""),
                "mean_e2el_ms": r.get("mean_e2el_ms", ""), "completed": r.get("completed", ""),
                "acceptance_length": acc, "total_input_tokens": r.get("total_input_tokens", ""),
                # P6: concurrency 1, one output token -> TTFT is the prefill time of one prompt
                "prefill_tok_s": (f"{r['total_input_tokens'] / r['completed'] / r['mean_ttft_ms'] * 1000:.1f}"
                                  if pset == "prefill" and r.get("completed") and r.get("mean_ttft_ms") else "")})


if __name__ == "__main__":
    main()
