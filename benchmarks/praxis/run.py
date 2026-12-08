# SPDX-License-Identifier: Apache-2.0
"""Runner of the practice set (practice test) against a running vLLM server (OpenAI API).

  python benchmarks/praxis/run.py --base-url http://127.0.0.1:8011 --tag octave_32k --rep 1 \
      --out out/octave_32k.r1.jsonl [--only code,tools,longctx,correction] \
      [--ctx 31000] [--long-seeds 1,2] [--pytest-python /path/python]
  python benchmarks/praxis/run.py --report out/*.jsonl          # markdown table

One JSONL line per task: tag, rep, id, category, ok, seconds, prompt/completion tokens, details.
Greedy (temperature 0, seed 0), thinking off. Request errors (e.g. prompt too long) are recorded as
`error` and count as fail.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import code_tasks  # noqa: E402
import longctx  # noqa: E402
import tool_tasks  # noqa: E402

TIMEOUT = 3600


class Client:
    def __init__(self, base_url, model=None):
        self.base = base_url.rstrip("/")
        self.model = model or self._get("/v1/models")["data"][0]["id"]

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=60) as r:
            return json.loads(r.read())

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:400].decode(errors='replace')}") from None

    def chat(self, messages, max_tokens, **kw):
        body = {"model": self.model, "messages": messages, "temperature": 0.0, "seed": 0,
                "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}, **kw}
        t0 = time.time()
        r = self.post("/v1/chat/completions", body)
        return r, time.time() - t0

    def count_tokens(self, text):
        return self.post("/tokenize", {"model": self.model, "messages": [{"role": "user", "content": text}]})["count"]


def _usage(acc, r):
    u = r.get("usage") or {}
    acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + (u.get("prompt_tokens") or 0)
    acc["completion_tokens"] = acc.get("completion_tokens", 0) + (u.get("completion_tokens") or 0)


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len) if blocks else None


def run_pytest(code, tests, python):
    with tempfile.TemporaryDirectory(prefix="praxis-") as d:
        with open(os.path.join(d, "solution.py"), "w") as f:
            f.write(code)
        with open(os.path.join(d, "test_task.py"), "w") as f:
            f.write(tests)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        try:
            p = subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_task.py"], cwd=d,
                               env=env, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return False, "pytest timeout (60 s)"
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-12:])
        return p.returncode == 0, tail


def do_code(cl, t, python):
    rec = {}
    r, dt = cl.chat([{"role": "user", "content": t["prompt"]}], 2048)
    _usage(rec, r)
    text = r["choices"][0]["message"].get("content") or ""
    code = extract_code(text)
    if code is None:
        ok, out = False, "no ```python block in the answer"
    else:
        ok, out = run_pytest(code, t["tests"], python)
    rec.update(ok=ok, seconds=round(dt, 2), details={"kind": t["kind"], "pytest": out,
                                                     "finish": r["choices"][0].get("finish_reason")},
               answer=text[:1500])
    return rec


def do_tools(cl, t):
    rec, calls, final, dt_sum = {}, [], None, 0.0
    msgs = [{"role": "user", "content": t["prompt"]}]
    steps = 0
    for steps in range(1, tool_tasks.MAX_STEPS + 1):
        r, dt = cl.chat(msgs, 512, tools=t["tools"], tool_choice="auto")
        dt_sum += dt
        _usage(rec, r)
        m = r["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            final = m.get("content") or ""
            break
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            res, args = tool_tasks.run_tool(t, tc["function"]["name"], tc["function"]["arguments"])
            calls.append((tc["function"]["name"], args))
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(res)})
    ok = final is not None and bool(t["check"](final, calls))
    rec.update(ok=ok, seconds=round(dt_sum, 2), answer=(final or "")[:4000],
               details={"steps": steps, "calls": [[n, a] for n, a in calls], "finished": final is not None})
    return rec


def do_long(cl, prompt, qs, meta):
    rec = {}
    r, dt = cl.chat([{"role": "user", "content": prompt}], 256)
    _usage(rec, r)
    text = r["choices"][0]["message"].get("content") or ""
    per_q = longctx.check(qs, text)
    rec.update(ok=all(q["ok"] for q in per_q), seconds=round(dt, 2), answer=text[:600],
               details={**meta, "questions": per_q})
    return rec


def run(a):
    cl = Client(a.base_url, a.model)
    only = set(a.only.split(","))
    jobs = []
    if "code" in only:
        jobs += [(t["id"], "code", lambda t=t: do_code(cl, t, a.pytest_python)) for t in code_tasks.TASKS]
    if "tools" in only:
        jobs += [(t["id"], "tools", lambda t=t: do_tools(cl, t)) for t in tool_tasks.TASKS]
    for ctx in a.ctx:
        if "longctx" in only:
            for s in a.long_seeds:
                qn = "" if a.questions == 4 else f"_q{a.questions}"
                jobs.append((f"long_{ctx // 1000}k_s{s}{qn}", "longctx", lambda s=s, ctx=ctx: do_long(
                    cl, *longctx.build_task(s, ctx, cl.count_tokens, False, a.stdlib_root, a.questions))))
        if "correction" in only:
            jobs.append((f"correction_{ctx // 1000}k", "correction", lambda ctx=ctx: do_long(
                cl, *longctx.build_task(100, ctx, cl.count_tokens, True, a.stdlib_root))))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n_ok = 0
    with open(a.out, "a") as f:
        for tid, cat, job in jobs:
            t0 = time.time()
            try:
                rec = job()
            except Exception as e:  # noqa: BLE001 - recorded, counts as fail
                rec = {"ok": False, "error": repr(e)[:600], "seconds": round(time.time() - t0, 2)}
            rec = {"tag": a.tag, "rep": a.rep, "id": tid, "category": cat, **rec}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_ok += bool(rec["ok"])
            print(f"{tid:28s} {'ok' if rec['ok'] else 'FAIL'} {rec['seconds']:7.1f}s"
                  + (f" ERR {rec['error'][:80]}" if rec.get("error") else ""), flush=True)
    print(f"{a.tag} rep {a.rep}: {n_ok}/{len(jobs)} ok")
    return n_ok, len(jobs)


def load(paths):
    """Rows of the JSONL files; tool tasks are re-checked with the current checkers (stored answer + calls),
    a changed verdict is kept in `rescored_from`."""
    checks = {t["id"]: t["check"] for t in tool_tasks.TASKS}
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["category"] == "tools" and not r.get("error") and r["id"] in checks:
                    d = r.get("details") or {}
                    ok = bool(d.get("finished")) and bool(checks[r["id"]](r.get("answer") or "",
                                                                            [tuple(c) for c in d.get("calls", [])]))
                    if ok != r["ok"]:
                        r["rescored_from"], r["ok"] = r["ok"], ok
                rows.append(r)
    return rows


def report(paths):
    rows = load(paths)
    tags = sorted({r["tag"] for r in rows})
    cats = ["code", "tools", "longctx", "correction"]
    out = ["| config | category | tasks per run | runs | pass (all runs) | pass per run | mean s/task | "
           "questions ok |", "|---|---|---:|---:|---:|---|---:|---:|"]
    for tag in tags:
        for cat in cats:
            rs = [r for r in rows if r["tag"] == tag and r["category"] == cat]
            if not rs:
                continue
            reps = sorted({r["rep"] for r in rs})
            per = [sum(r["ok"] for r in rs if r["rep"] == k) for k in reps]
            n = len([r for r in rs if r["rep"] == reps[0]])
            qs = [q for r in rs for q in (r.get("details") or {}).get("questions", [])]
            qtxt = f"{sum(q['ok'] for q in qs)}/{len(qs)}" if qs else "–"
            mean = sum(r["seconds"] for r in rs) / len(rs)
            resc = sum(1 for r in rs if "rescored_from" in r)
            out.append(f"| {tag} | {cat} | {n} | {len(reps)} | {sum(per)}/{len(rs)}{'*' * bool(resc)} | "
                       f"{' / '.join(map(str, per))} | {mean:.1f} | {qtxt} |")
    out.append("\n`*` = tool verdicts re-checked with the current checkers (stored answer + calls), see docs/WRITEUP.md.")
    return "\n".join(out)


def failures(paths):
    """One block per failed task run: config, id, reason, short excerpt."""
    out = []
    for r in load(paths):
        if r["ok"]:
            continue
        d = r.get("details") or {}
        if r.get("error"):
            why = "error: " + r["error"][:200]
        elif r["category"] == "code":
            why = "pytest: " + " | ".join((d.get("pytest") or "").splitlines()[-3:])[:300]
        elif r["category"] == "tools":
            why = f"calls={json.dumps(d.get('calls'))[:250]} finished={d.get('finished')}"
        else:
            why = "; ".join(f"{q['key']}({q['type']},{q['depth']}) want {q['expected']!r} got {q['got']!r}"
                            for q in d.get("questions", []) if not q["ok"])
        out.append(f"- {r['tag']} r{r['rep']} {r['id']}: {why}\n  answer: "
                   + (r.get("answer") or "").replace("\n", " ")[:240])
    return "\n".join(out)


def compare(paths, tag_a, tag_b):
    """Byte-identical final answers: rep 1 vs rep 2 inside each config, and config A vs B (same rep)."""
    rows = load(paths)
    ans = {(r["tag"], r["rep"], r["id"]): r.get("answer") for r in rows}
    out = []
    for tag in (tag_a, tag_b):
        keys = [k for k in ans if k[0] == tag and k[1] == 1 and (tag, 2, k[2]) in ans]
        same = sum(ans[k] == ans[(tag, 2, k[2])] for k in keys)
        out.append(f"{tag}: rep1 == rep2 for {same}/{len(keys)} tasks")
    for rep in (1, 2):
        keys = [k for k in ans if k[0] == tag_a and k[1] == rep and (tag_b, rep, k[2]) in ans]
        same = [k[2] for k in keys if ans[k] == ans[(tag_b, rep, k[2])]]
        diff = sorted(k[2] for k in keys if ans[k] != ans[(tag_b, rep, k[2])])
        if keys:
            out.append(f"rep {rep}: {tag_a} == {tag_b} for {len(same)}/{len(keys)} tasks; different: {', '.join(diff)}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--failures", action="store_true", help="with --report: list failed tasks")
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"), help="with --report: identical answers")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011")
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--only", default="code,tools,longctx,correction")
    ap.add_argument("--ctx", type=int, action="append", default=None, help="prompt tokens of long tasks")
    ap.add_argument("--long-seeds", default="1,2")
    ap.add_argument("--stdlib-root", default=None)
    ap.add_argument("--questions", type=int, default=4, help="questions per long-context prompt")
    ap.add_argument("--pytest-python", default=sys.executable)
    a = ap.parse_args()
    if a.report:
        print(report(a.report))
        if a.failures:
            print("\n" + failures(a.report))
        if a.compare:
            print("\n" + compare(a.report, *a.compare))
        return
    if not (a.tag and a.out):
        ap.error("--tag and --out are required")
    a.ctx = a.ctx or [31000]
    a.long_seeds = [int(x) for x in a.long_seeds.split(",") if x]
    run(a)


if __name__ == "__main__":
    main()
