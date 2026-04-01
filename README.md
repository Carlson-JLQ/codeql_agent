# ql_agentic Prototype

This repository now contains a research-prototype implementation of the closed-loop multi-agent CodeQL query synthesis framework.

## What is included

- `ql_agentic/knowledge_base.py`
  - normalizes existing collected assets into:
    - `API Symbol KB`
    - `Meta Operation KB`
    - `Example Query KB`
    - `Doc KB`
- `ql_agentic/retrieval.py`
  - provides a unified retrieval layer over normalized JSONL artifacts
- `ql_agentic/agents.py`
  - includes `PlanAgent`, `GenAgent`, and `ValidAgent`
  - now supports real LLM-driven planning, query generation, and compile repair
- `ql_agentic/sandbox.py`
  - provides a small read-only Python sandbox for tool snippets
- `ql_agentic/llm.py`
  - loads `.env`
  - creates an OpenAI-compatible LLM client
  - currently works with the local DeepSeek-style configuration as well
- `ql_agentic/codeql_executor.py`
  - runs real `codeql query compile`, `codeql database create`, and `codeql database analyze`
- `ql_agentic/experiment_loader.py`
  - loads experiment inputs like `experiment/gjb8114/rule_codeql/jgb8114_single_rules.json`
- `ql_agentic/orchestrator.py`
  - coordinates the closed loop:
    - `INIT -> PLAN -> GENERATE -> VALIDATE_COMPILE -> COMPILE_REPAIR_LOOP -> VALIDATE_TEST -> REVISE -> SUCCESS/STOP`
- `ql_agentic/cli.py`
  - runs the prototype from a JSON spec

## Run

```bash
python -m ql_agentic.cli run_spec.example.json --project-root /root/codeql_agent
```

For experiment JSON input:

```bash
python -m ql_agentic.cli \
  /root/codeql_agent/experiment/gjb8114/rule_codeql/jgb8114_single_rules.json \
  --rule-main-title use-uncheck-pointer-after-malloc \
  --project-root /root/codeql_agent
```

Using the `code_check` conda environment:

```bash
/root/codeql_agent/scripts/run_gjb8114_agent.sh \
  /root/codeql_agent/experiment/gjb8114/rule_codeql/jgb8114_single_rules.json \
  use-uncheck-pointer-after-malloc
```

If you want to run the new LLM-driven path directly, keep a project-root `.env` with compatible fields such as:

```env
DEEPSEEK_API_KEY=...
DEEPSEEK_BASE_URL=...
MODEL_NAME=deepseek
```

The runner loads `.env` automatically. `MODEL_NAME=deepseek` is normalized to `deepseek-chat` by default.

Useful flags:

```bash
python -m ql_agentic.experiment_runner SPEC.json \
  --project-root /root/codeql_agent \
  --rule-main-title use-uncheck-pointer-after-malloc \
  --max-positive-cases 1 \
  --max-negative-cases 1 \
  --llm-temperature 0.1 \
  --llm-max-tool-rounds 1
```

To turn on conservative compile-salvage for debugging only:

```bash
python -m ql_agentic.experiment_runner SPEC.json \
  --project-root /root/codeql_agent \
  --rule-main-title use-uncheck-pointer-after-malloc \
  --enable-compile-salvage
```

During execution, the runner now emits real-time progress logs to `stderr`, so long-running experiments will show the current phase, compile state, and per-case analysis progress directly in the terminal. It also writes:

- `runs/.../status.json`
  - latest current status snapshot
- `runs/.../progress.jsonl`
  - append-only event log for the whole run

To force the old deterministic path:

```bash
python -m ql_agentic.experiment_runner SPEC.json \
  --project-root /root/codeql_agent \
  --rule-main-title use-uncheck-pointer-after-malloc \
  --disable-llm
```

## Notes

- This is a research prototype skeleton, not a production agent framework.
- Main evaluation now keeps conservative compile-salvage disabled by default. If compile repair cannot produce a compilable query, the round is reported as a compile failure instead of silently swapping in a broad fallback query.
- `--enable-compile-salvage` keeps the old conservative fallback available for debugging runs, and the run artifacts record `used_compile_salvage=true/false`.
- Compile failures now persist stderr details in `progress.jsonl` and each `round_k/trace.json`.
- `PlanAgent` subgoals now drive retrieval one by one, and each subgoal's `source_preferences` controls which knowledge sources are queried first.
- `GenAgent` now has explicit knowledge tools for symbol, example, import, and compile-error lookup instead of relying on one static retrieval bundle.
- `GenAgent` also performs compile-in-the-loop checks during subgoal execution, so query drafting can react to real CodeQL compiler errors before `ValidAgent` starts full validation.
- The prototype is grounded in the current local collection artifacts:
  - `codeql_collect/codeql_api_collect/cpp_api.json`
  - `codeql_collect/codeql_query_op/codeql_query_op.json`
  - `codeql_collect/codeql_query_op/codeql_code_cpp.json`
- If `codeql_collect/codeql_language_guide/cpp` is populated, the builder will also normalize those docs into `Doc KB`.
