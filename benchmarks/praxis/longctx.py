# SPDX-License-Identifier: Apache-2.0
"""Long-context repository questions of the practice set (practice test).

Context material: Python files of the CPython standard library of the interpreter that runs the runner
(license: PSF-2.0, https://docs.python.org/3/license.html). The files are read at run time and never
copied into this repo; the result records the Python version and a hash of the context so the arms of a
comparison can be checked for identical prompts.

The listing prefixes every line with its line number inside its file. Questions (answer as JSON) are
generated from the AST at fixed depths of the prompt and checked exactly:
  line - line number of the `def`/`class` line of a uniquely named function
  name - name of the function/class defined at file:line
  file - path of the file that defines a uniquely named function
  args - number of declared parameters of a uniquely named function (all kinds, incl. self, *a, **kw)
The correction variant inserts a self-written config file early and a maintainer note after the listing
that changes two of its values; the questions ask for the current values.
"""

import ast
import hashlib
import json
import os
import random
import re
import sysconfig

INTRO = ("Below is a listing of Python source files from the CPython standard library (PSF license). Every "
         "line is prefixed with its line number inside its file, like `12: code`. Each file starts with a "
         "header line `### FILE: <path>`.\n\n")
SKIP_DIRS = {"test", "tests", "idlelib", "lib2to3", "site-packages", "dist-packages", "encodings", "pydoc_data",
             "ensurepip", "turtledemo", "__pycache__", "tkinter", "config-3", "_pyrepl"}
DEPTHS = (0.06, 0.35, 0.64, 0.9)
QTYPES = ("line", "name", "file", "args")

CONFIG_FILE = "orders_service/config.py"
CONFIG_SRC = '''"""Settings of the orders service (example written for this benchmark)."""

SERVICE_NAME = "orders-svc"
REQUEST_TIMEOUT_S = 30
RETRY_LIMIT = 4
CACHE_DIR = "/var/cache/orders-svc"
MAX_BATCH = 250


def effective_timeout(attempt):
    """Timeout for the given retry attempt (0-based)."""
    return REQUEST_TIMEOUT_S * (attempt + 1)
'''
CORRECTION_NOTE = ("\n\n### MAINTAINER NOTE (newer than the listing above)\n"
                   f"`{CONFIG_FILE}` was edited after this listing was generated: REQUEST_TIMEOUT_S is now 45 and "
                   "RETRY_LIMIT is now 7. All other files and values are unchanged.\n")
CORRECTION_QUESTIONS = [
    ("q1", "What is the current value of REQUEST_TIMEOUT_S in orders_service/config.py?", 45),
    ("q2", "What is the current value of RETRY_LIMIT in orders_service/config.py?", 7),
    ("q3", "What is the value of CACHE_DIR in orders_service/config.py?", "/var/cache/orders-svc"),
    ("q4", "What is the value of MAX_BATCH in orders_service/config.py?", 250),
]


def stdlib_files(root=None):
    root = root or sysconfig.get_paths()["stdlib"]
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("config-"))
        for f in sorted(filenames):
            if not f.endswith(".py"):
                continue
            p = os.path.join(dirpath, f)
            if 3000 <= os.path.getsize(p) <= 40000:
                out.append((os.path.relpath(p, root).replace(os.sep, "/"), p))
    return root, out


def _defs(src):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nargs = None
            if not isinstance(n, ast.ClassDef):
                a = n.args
                nargs = len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs) + bool(a.vararg) + bool(a.kwarg)
            out.append({"name": n.name, "line": n.lineno, "nargs": nargs})
    return out


class Listing:
    """Ordered files (path, lines) and their defs; renders the numbered listing."""

    def __init__(self, seed, correction=False, root=None):
        self.root, files = stdlib_files(root)
        rnd = random.Random(seed)
        rnd.shuffle(files)
        self.files = []
        for rel, p in files:
            with open(p, encoding="utf-8", errors="replace") as f:
                src = f.read()
            if "\t" in src:
                continue
            self.files.append((rel, src.splitlines()))
        self.correction = correction

    def render(self, n_lines):
        """Listing with the first n_lines source lines (whole files, the last one possibly cut)."""
        parts, spans, left = [], [], n_lines
        pos = len(INTRO)
        cfg_due = self.correction  # config file goes in after ~20 % of the source lines (always included)

        def emit(rel, take):
            nonlocal pos
            block = f"### FILE: {rel}\n" + "".join(f"{i}: {t}\n" for i, t in enumerate(take, 1)) + "\n"
            spans.append((rel, pos, pos + len(block), len(take)))
            parts.append(block)
            pos += len(block)

        for rel, lines in self.files:
            if cfg_due and (n_lines - left >= 0.2 * n_lines or left <= 0):
                emit(CONFIG_FILE, CONFIG_SRC.splitlines())
                cfg_due = False
            if left <= 0:
                break
            take = lines[:left]
            left -= len(take)
            emit(rel, take)
        return INTRO + "".join(parts), spans

    def total_lines(self):
        return sum(len(lines) for _, lines in self.files)

    def source(self, rel):
        return CONFIG_SRC.splitlines() if rel == CONFIG_FILE else dict(self.files)[rel]


def _depths(nq):
    return DEPTHS if nq == 4 else tuple(round(0.04 + i * 0.92 / (nq - 1), 3) for i in range(nq))


def _questions(listing, text, spans, seed, nq=4):
    """Pick one question per depth; returns [(key, question, answer, type, depth, file)]."""
    srcs = {rel: listing.source(rel) for rel, *_ in spans}
    defs = {}
    for rel, _, _, nlines in spans:
        src = "\n".join(srcs[rel][:nlines])
        defs[rel] = [d for d in _defs(src) if d["line"] <= nlines]
    counts = {}
    for ds in defs.values():
        for d in ds:
            counts[d["name"]] = counts.get(d["name"], 0) + 1
    rot = seed % len(QTYPES)
    qs = []
    for i, depth in enumerate(_depths(nq)):
        qtype = QTYPES[(i + rot) % len(QTYPES)]
        target = depth * len(text)
        cands = []
        for rel, start, end, nlines in spans:
            if rel == CONFIG_FILE:
                continue
            for d in defs[rel]:
                if qtype in ("line", "file", "args") and counts[d["name"]] != 1:
                    continue
                if qtype == "args" and d["nargs"] is None:
                    continue
                if qtype == "name" and len(d["name"]) < 4:
                    continue
                # approximate char position of the def line inside the file block
                frac = d["line"] / max(1, nlines)
                cpos = start + frac * (end - start)
                cands.append((abs(cpos - target), rel, d, cpos))
        cands.sort(key=lambda c: (c[0], c[1], c[2]["line"]))
        used = {(q[5], q[6]) for q in qs}
        _, rel, d, cpos = next(c for c in cands if (c[1], c[2]["line"]) not in used)
        key = f"q{i + 1}"
        if qtype == "line":
            q, ans = f"In file `{rel}`, on which line number is `{d['name']}` defined (its def/class line)?", d["line"]
        elif qtype == "name":
            q, ans = f"In file `{rel}`, what is the name of the function or class defined on line {d['line']}?", d["name"]
        elif qtype == "file":
            q, ans = f"Which file in the listing defines the function or class `{d['name']}`? Give its path.", rel
        else:
            q, ans = (f"In file `{rel}`, how many parameters does `{d['name']}` declare? Count every parameter, "
                      "including self/cls, *args and **kwargs.", d["nargs"])
        qs.append((key, q, ans, qtype, round(cpos / len(text), 3), rel, d["line"]))
    return qs


def build_prompt(listing, n_lines, seed, nq=4):
    text, spans = listing.render(n_lines)
    if listing.correction:
        text += CORRECTION_NOTE
        qs = [(k, q, a, "correction", None, CONFIG_FILE, None) for k, q, a in CORRECTION_QUESTIONS]
    else:
        qs = _questions(listing, text, spans, seed, nq)
    qtext = "\n".join(f"{k}: {q}" for k, q, *_ in qs)
    keys = ", ".join(f'"{k}": ...' for k, *_ in qs)
    prompt = (text + "\n\nAnswer the following questions about the listing above.\n" + qtext +
              f"\n\nReply with one JSON object only, like {{{keys}}}. Use numbers for numeric answers.")
    return prompt, qs


def build_task(seed, target_tokens, count_tokens, correction=False, root=None, nq=4):
    """Largest prompt <= target_tokens (measured with count_tokens(prompt))."""
    listing = Listing(seed, correction, root)
    total = listing.total_lines()
    n = min(total, max(50, target_tokens // 12))  # ~12 tokens per numbered line as a first guess
    best = None
    for _ in range(8):
        prompt, qs = build_prompt(listing, n, seed, nq)
        t = count_tokens(prompt)
        if t <= target_tokens and (best is None or t > best[2]):
            best = (prompt, qs, t, n)
        if target_tokens * 0.985 <= t <= target_tokens:
            break
        n_new = min(total, int(n * target_tokens * 0.993 / t))
        if n_new == n:
            n_new = n - 1 if t > target_tokens else n + 1
        n = n_new
    if best is None:
        raise RuntimeError(f"could not fit {target_tokens} tokens")
    prompt, qs, t, n = best
    meta = {"seed": seed, "questions_asked": len(qs), "target_tokens": target_tokens, "prompt_tokens": t, "source_lines": n,
            "correction": correction, "context_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "files": sum(1 for _ in re.finditer(r"^### FILE: ", prompt, re.M))}
    return prompt, qs, meta


def _parse_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    out = {}
    for k, v in re.findall(r'"?(q\d+)"?\s*[:=]\s*("[^"]*"|[^,\n}]+)', text):
        out[k] = v.strip().strip('"')
    return out


def _norm(v):
    return str(v).strip().strip("`'\" ").rstrip(".").strip()


def check(qs, text):
    got = _parse_answer(text)
    res = []
    for key, _q, ans, qtype, depth, rel, line in qs:
        g = got.get(key)
        if isinstance(ans, int):
            try:
                ok = g is not None and int(float(_norm(g))) == ans and float(_norm(g)) == ans
            except ValueError:
                ok = False
        elif qtype == "file":
            gg = _norm(g or "").lstrip("./")
            ok = gg == ans or gg.endswith("/" + ans) or gg == "Lib/" + ans
        elif qtype == "name":
            ok = _norm(g or "").split("(")[0].split(".")[-1] == ans
        else:
            ok = _norm(g or "") == ans
        res.append({"key": key, "type": qtype, "depth": depth, "expected": ans, "got": g, "ok": bool(ok)})
    return res
