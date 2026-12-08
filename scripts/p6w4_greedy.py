#!/usr/bin/env python3
"""P6 step 5 (P6): greedy output check for speculative decoding (DFlash2 changes the speed, not the output).

Sends every prompt of benchmarks/e2e/prompts/{code,prose}.jsonl once, one at a time, temperature 0, MAX_TOKENS
(256) new tokens, to the running server and stores the full generated text (reasoning + content; the reasoning
parser splits them, and `vllm bench serve --save-detailed` only keeps `content`, which is empty while the model
still thinks). Compare two output files with --compare: identical outputs and the common prefix share.

    python scripts/p6w4_greedy.py --port 8011 --out <row dir>/greedy.json
    python scripts/p6w4_greedy.py --compare a.json b.json
"""
import argparse
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def post(port, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(port, out, max_tokens):
    res = []
    for set_ in ("code", "prose"):
        with open(os.path.join(ROOT, "benchmarks", "e2e", "prompts", f"{set_}.jsonl")) as fh:
            prompts = [json.loads(line)["prompt"] for line in fh if line.strip()]
        for i, p in enumerate(prompts):
            j = post(port, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": p}],
                            "temperature": 0, "max_tokens": max_tokens, "seed": 0})
            m = j["choices"][0]["message"]
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            res.append({"set": set_, "idx": i, "text": reasoning + "\n<content>\n" + (m.get("content") or ""),
                        "completion_tokens": j["usage"]["completion_tokens"]})
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"{len(res)} outputs -> {out}")


def prefix_share(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i / max(len(a), len(b), 1)


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    stats = {}
    for x, y in zip(A, B):
        assert (x["set"], x["idx"]) == (y["set"], y["idx"])
        s = stats.setdefault(x["set"], [0, 0, []])
        s[0] += x["text"] == y["text"]
        s[1] += 1
        s[2].append(prefix_share(x["text"], y["text"]))
    return {k: {"identical": v[0], "n": v[1], "prefix_share_mean": round(sum(v[2]) / v[1], 4),
                "prefix_share_min": round(min(v[2]), 4)} for k, v in stats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("OCTAVE_PORT", 8011)))
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_TOKENS", 256)))
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        print(json.dumps(compare(*a.compare)))
    else:
        run(a.port, a.out, a.max_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
