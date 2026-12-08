# Practice task set (practice test)

Real tasks with automatic checking, run against a running vLLM server (OpenAI API).

| Category | File | Tasks | Check |
|---|---|---:|---|
| code | `code_tasks.py` | 12 (5 bug fixes, 5 functions from a spec, 2 refactorings) | answer saved as `solution.py`, own pytest file per task (60 s timeout) |
| tools | `tool_tasks.py` | 7 (multi-step, the runner executes the tools; one task checks that no tool is needed) | final answer + list of tool calls |
| longctx | `longctx.py` | per context length 2 contexts × 4 questions | line/name/file/parameter count from the AST, exact match; depths 6/35/64/90 % |
| correction | `longctx.py` | per context length 1 context × 4 questions | config file at ~20 %, a maintenance note at the end changes two values; the current values are asked |

Content: the code and tool tasks, the config file and the note were written for this repository. The long-context
material is source files of the Python standard library of the interpreter that runs the runner (PSF-2.0,
https://docs.python.org/3/license.html); they are read at run time, not copied into the repository. Every line carries
its line number, so the questions cannot be answered from memory. `context_sha256` in the result shows that both arms
got the same prompt.

    python benchmarks/praxis/selftest.py            # CPU self-test against fake_server.py (oracle: all green, bad: all red)
    python benchmarks/praxis/run.py --base-url http://127.0.0.1:8011 --tag octave_32k --rep 1 \
        --out out/octave_32k.r1.jsonl --ctx 31000 --pytest-python <python with pytest>
    python benchmarks/praxis/run.py --report out/*.jsonl

Requests: temperature 0, `seed` 0, thinking off (`chat_template_kwargs.enable_thinking=false`); code 2048, tools 512,
long context 256 output tokens. Start the server first (`scripts/serve_octave.sh`, see the top-level README).
