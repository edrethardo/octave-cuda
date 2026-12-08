# SPDX-License-Identifier: Apache-2.0
"""Fake OpenAI/vLLM server for the CPU self-test of the practice runner (practice test).

mode "oracle": answers every task correctly (code: reference solution; tools: scripted trajectory;
long context: solves the questions by scanning the numbered listing in the prompt, independent of the AST
code that generated them). mode "bad": plausible wrong answers (code: the given file unchanged or an
empty module; long context: line numbers +1, old values before the correction; tools: no tool call).
"""

import ast
import json
import re
import sys
import os
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import code_tasks  # noqa: E402
import tool_tasks  # noqa: E402

CODE = {t["prompt"]: t for t in code_tasks.TASKS}
TOOLS = {t["prompt"]: t for t in tool_tasks.TASKS}


def _files(prompt):
    files, cur = {}, None
    for line in prompt.splitlines():
        m = re.match(r"### FILE: (.+)$", line)
        if m:
            cur = files.setdefault(m.group(1), {})
            continue
        m = re.match(r"(\d+): (.*)$", line)
        if cur is not None and m:
            cur[int(m.group(1))] = m.group(2)
        elif not line.strip() == "" and cur is not None and not m:
            cur = None
    return files


def _def_line(lines, name):
    for no in sorted(lines):
        if re.match(rf"\s*(async\s+def|def|class)\s+{re.escape(name)}\b", lines[no]):
            return no
    return None


def _nargs(lines, no):
    buf = []
    for k in range(no, no + 60):
        buf.append(lines.get(k, ""))
        try:
            node = ast.parse(textwrap.dedent("\n".join(buf)) + "\n    pass").body[0]
            a = node.args
            return len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs) + bool(a.vararg) + bool(a.kwarg)
        except SyntaxError:
            continue
    return None


def solve_long(prompt, bad):
    files = _files(prompt)
    ans = {}
    note = prompt.split("### MAINTAINER NOTE", 1)
    for key, q in re.findall(r"^(q\d+): (.+)$", prompt, re.M):
        if len(note) > 1:
            var = re.search(r"value of (\w+)", q).group(1)
            m = re.search(rf"{var} is now (\S+?)(?: and|\.|,|$)", note[1])
            if m and not bad:
                ans[key] = int(m.group(1))
            else:
                cfg = files["orders_service/config.py"]
                val = next(v.split("=", 1)[1].strip() for v in cfg.values() if v.startswith(var + " ="))
                ans[key] = int(val) if val.isdigit() else val.strip('"')
            continue
        m = re.match(r"In file `(.+?)`, on which line number is `(\w+)`", q)
        if m:
            ans[key] = _def_line(files[m.group(1)], m.group(2)) + bad
            continue
        m = re.match(r"In file `(.+?)`, what is the name .* on line (\d+)\?", q)
        if m:
            name = re.match(r"\s*(?:async\s+def|def|class)\s+(\w+)", files[m.group(1)][int(m.group(2))]).group(1)
            ans[key] = name + ("_x" if bad else "")
            continue
        m = re.match(r"Which file .* `(\w+)`", q)
        if m:
            hit = [f for f, lines in files.items() if _def_line(lines, m.group(1))]
            other = [f for f in files if f not in hit]
            ans[key] = other[0] if bad else hit[0]
            continue
        m = re.match(r"In file `(.+?)`, how many parameters does `(\w+)`", q)
        if m:
            lines = files[m.group(1)]
            ans[key] = _nargs(lines, _def_line(lines, m.group(2))) + bad
    return json.dumps(ans)


class Handler(BaseHTTPRequestHandler):
    mode = "oracle"

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._send({"data": [{"id": "fake-model"}]})
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = "".join(m.get("content") or "" for m in body.get("messages", []))
        if self.path == "/tokenize":
            return self._send({"count": len(text) // 4})
        if self.path != "/v1/chat/completions":
            return self._send({"error": "not found"}, 404)
        if len(text) // 4 > 140000:
            return self._send({"error": "prompt too long"}, 400)
        bad = self.mode == "bad"
        msgs = body["messages"]
        first = msgs[0]["content"]
        msg = {"role": "assistant", "content": ""}
        if first in CODE:
            t = CODE[first]
            given = re.search(r"```python\n(.*?)```", first, re.S)
            code = (given.group(1) if given else "pass\n") if bad else t["reference"]
            msg["content"] = "```python\n" + code + "```"
        elif first in TOOLS:
            t = TOOLS[first]
            step = sum(1 for m in msgs if m["role"] == "assistant")
            plan = t["oracle"][min(step, len(t["oracle"]) - 1)]
            if bad:
                msg["content"] = "I am not able to help with that."
            elif "calls" in plan:
                msg["tool_calls"] = [{"id": f"call_{step}_{i}", "type": "function",
                                      "function": {"name": n, "arguments": json.dumps(a)}}
                                     for i, (n, a) in enumerate(plan["calls"])]
            else:
                msg["content"] = plan["final"]
        elif "### FILE:" in first:
            msg["content"] = solve_long(first, bad)
        else:
            msg["content"] = "?"
        n_in = len(text) // 4
        self._send({"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": n_in, "completion_tokens": len(msg["content"]) // 4 + 1}})


def start(mode="oracle", port=0):
    h = type("H", (Handler,), {"mode": mode})
    srv = ThreadingHTTPServer(("127.0.0.1", port), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    s = start(sys.argv[1] if len(sys.argv) > 1 else "oracle", int(sys.argv[2]) if len(sys.argv) > 2 else 8099)
    print("fake server on", s.server_address, flush=True)
    threading.Event().wait()
