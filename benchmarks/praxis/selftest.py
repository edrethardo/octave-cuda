# SPDX-License-Identifier: Apache-2.0
"""CPU self-test of the practice runner against the fake server (practice test).

  python benchmarks/praxis/selftest.py          # needs pytest importable by this interpreter

oracle mode: every task must pass; bad mode: every task must fail (proves the checkers can say no).
"""

import json
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import code_tasks  # noqa: E402
import fake_server  # noqa: E402
import longctx  # noqa: E402
import run  # noqa: E402
import tool_tasks  # noqa: E402

CTX = [6000, 30000]


def _run(mode):
    srv = fake_server.start(mode)
    try:
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.jsonl")
            a = types.SimpleNamespace(base_url=f"http://127.0.0.1:{srv.server_address[1]}", model=None, tag=mode,
                                      rep=1, out=out, only="code,tools,longctx,correction", ctx=CTX,
                                      long_seeds=[1, 2], stdlib_root=None, pytest_python=sys.executable,
                                      questions=4)
            run.run(a)
            with open(out) as f:
                rows = [json.loads(x) for x in f]
            table = run.report([out])
    finally:
        srv.shutdown()
    return rows, table


class SelfTest(unittest.TestCase):
    def test_oracle_all_pass(self):
        rows, table = _run("oracle")
        n = len(code_tasks.TASKS) + len(tool_tasks.TASKS) + len(CTX) * 3
        self.assertEqual(len(rows), n)
        bad = [(r["id"], r.get("error"), (r.get("details") or {}).get("pytest")) for r in rows if not r["ok"]]
        self.assertEqual(bad, [])
        long_rows = [r for r in rows if r["category"] == "longctx"]
        for r in long_rows:
            d = r["details"]
            self.assertLessEqual(d["prompt_tokens"], d["target_tokens"])
            self.assertGreater(d["prompt_tokens"], 0.95 * d["target_tokens"])
            self.assertEqual(len(d["questions"]), 4)
            depths = [q["depth"] for q in d["questions"]]
            if d["target_tokens"] >= 30000:  # tiny contexts may lack a def near the end
                self.assertTrue(depths[0] < 0.1 and depths[-1] > 0.85, depths)
        self.assertIn("| oracle | code |", table)

    def test_bad_all_fail(self):
        rows, _ = _run("bad")
        good = [r["id"] for r in rows if r["ok"]]
        self.assertEqual(good, [])
        corr = [r for r in rows if r["category"] == "correction"]
        for r in corr:  # old values are rejected, unchanged values are accepted
            oks = [q["ok"] for q in r["details"]["questions"]]
            self.assertEqual(oks, [False, False, True, True])
        long_q = [q for r in rows if r["category"] == "longctx" for q in r["details"]["questions"]]
        self.assertTrue(long_q and not any(q["ok"] for q in long_q))

    def test_questions_deterministic(self):
        count = lambda s: len(s) // 4  # noqa: E731
        p1, q1, m1 = longctx.build_task(1, 8000, count)
        p2, q2, m2 = longctx.build_task(1, 8000, count)
        self.assertEqual((p1, m1["context_sha256"]), (p2, m2["context_sha256"]))
        p3, _, _ = longctx.build_task(2, 8000, count)
        self.assertNotEqual(p1, p3)

    def test_many_questions(self):
        count = lambda s: len(s) // 4  # noqa: E731
        p, qs, m = longctx.build_task(3, 30000, count, nq=12)
        self.assertEqual(len(qs), 12)
        self.assertEqual(len({(q[5], q[6]) for q in qs}), 12)
        ans = json.loads(fake_server.solve_long(p, False))
        self.assertTrue(all(r["ok"] for r in longctx.check(qs, json.dumps(ans))))

    def test_parse_answer_variants(self):
        qs = [("q1", "", 12, "line", 0.1, "a.py", 12), ("q2", "", "foo", "name", 0.5, "a.py", 3),
              ("q3", "", "x/y.py", "file", 0.7, "x/y.py", 1)]
        txt = 'Sure:\n```json\n{"q1": "12", "q2": "`foo()`", "q3": "./x/y.py"}\n```'
        self.assertEqual([r["ok"] for r in longctx.check(qs, txt)], [True, True, True])
        self.assertEqual([r["ok"] for r in longctx.check(qs, '{"q1": 13, "q2": "bar", "q3": "y.py"}')],
                         [False, False, False])


if __name__ == "__main__":
    unittest.main(verbosity=1)
