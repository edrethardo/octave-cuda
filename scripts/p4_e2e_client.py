# SPDX-License-Identifier: Apache-2.0
"""P4 E2E checks against a running `vllm serve` (OpenAI API), P4.

  python scripts/p4_e2e_client.py --port 8011 --out results/p4/e2e_<kv>.json [--needle-tokens 32000]

Checks (decided before the run): math 17*23 -> "391" in the answer; code:
the returned is_prime passes 8 fixed cases when executed; tool call:
get_weather called with "Berlin" in the arguments; needle: the 6-digit code
hidden at 50 % depth of a ~32K-token haystack is in the answer. Greedy
(temperature 0), thinking off.
"""

import argparse
import json
import re
import time
import urllib.request

MODEL = "qwen4-35b-a3b"


def post(port, path, body, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(port, messages, max_tokens=512, **kw):
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        **kw,
    }
    t0 = time.time()
    r = post(port, "/v1/chat/completions", body)
    return r, time.time() - t0


def check_math(port):
    r, dt = chat(port, [{"role": "user", "content": "What is 17*23? Answer with the number only."}], 64)
    text = r["choices"][0]["message"].get("content") or ""
    return {"ok": "391" in text, "answer": text[:200], "seconds": dt}


def check_code(port):
    r, dt = chat(
        port,
        [{"role": "user", "content": "Write a Python function is_prime(n) that returns True if n is a prime "
          "number and False otherwise. Reply with one ```python code block only."}],
        512,
    )
    text = r["choices"][0]["message"].get("content") or ""
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    ok, err = False, None
    if m:
        ns: dict = {}
        try:
            exec(m.group(1), ns)  # noqa: S102 - model output in a throwaway namespace
            cases = {0: False, 1: False, 2: True, 3: True, 4: False, 17: True, 91: False, 7919: True}
            ok = all(bool(ns["is_prime"](k)) == v for k, v in cases.items())
        except Exception as e:  # noqa: BLE001
            err = repr(e)
    return {"ok": ok, "error": err, "answer": text[:600], "seconds": dt}


def check_tool(port):
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]},
        },
    }]
    r, dt = chat(port, [{"role": "user", "content": "What is the weather in Berlin right now?"}], 256,
                 tools=tools, tool_choice="auto")
    calls = r["choices"][0]["message"].get("tool_calls") or []
    ok = any(c["function"]["name"] == "get_weather" and "Berlin" in c["function"]["arguments"] for c in calls)
    return {"ok": ok, "tool_calls": calls, "content": (r["choices"][0]["message"].get("content") or "")[:200],
            "seconds": dt}


FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ")


def check_needle(port, target_tokens):
    code = "482917"
    needle = f" The secret code for the vault is {code}. Remember it. "
    question = "What is the secret code for the vault? Answer with the code only."

    def build(n_fill):
        half = FILLER * (n_fill // 2)
        return half + needle + half

    def ntok(text):
        r = post(port, "/tokenize", {"model": MODEL, "messages": [{"role": "user", "content": text + "\n\n" + question}]})
        return r["count"]

    n = target_tokens // 20  # filler block ~ 20 tokens
    for _ in range(4):  # adjust to the target size
        got = ntok(build(n))
        n = max(2, int(n * target_tokens / got))
    text = build(n)
    prompt_tokens = ntok(text)
    r, dt = chat(port, [{"role": "user", "content": text + "\n\n" + question}], 32)
    ans = r["choices"][0]["message"].get("content") or ""
    return {"ok": code in ans, "answer": ans[:200], "prompt_tokens": prompt_tokens,
            "usage": r.get("usage"), "seconds": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--out", required=True)
    ap.add_argument("--needle-tokens", type=int, default=32000)
    a = ap.parse_args()
    res = {}
    for name, fn in [("math", check_math), ("code", check_code), ("tool", check_tool)]:
        try:
            res[name] = fn(a.port)
        except Exception as e:  # noqa: BLE001
            res[name] = {"ok": False, "error": repr(e)}
        print(name, res[name]["ok"], flush=True)
    try:
        res["needle"] = check_needle(a.port, a.needle_tokens)
    except Exception as e:  # noqa: BLE001
        res["needle"] = {"ok": False, "error": repr(e)}
    print("needle", res["needle"]["ok"], res["needle"].get("prompt_tokens"), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
