# Hurdle (`togethercomputer/hurdle@0.5.0`) Agent Evaluation Against Local `ingine-serve` (`Inkling-2-Mini`)

Switchboard queue item `#1652` (`key=hurdle-agent-eval-20261130`), executed `2026-12-01 UTC`.

## Headline Results

| Metric | Measured Result |
|---|---|
| Overall designed-matrix match | **15 / 16 (93.8%)** |
| Unmodified upstream Hurdle suites (`copy-message`, `concurrency-smoke`, `kitchen-sink`) | **14 / 14 (100.0%)** designed-matrix match; **9 / 9 (100.0%)** pass on pass-designed tasks |
| Adapted OpenAI-compatible API/SDK suite (`local-api`) | **1 / 2 (50.0%)** (`local-tool-calling-agent-loop` PASS 5/5; `local-api-basic` FAIL 4/5) |
| Pass rate across all pass-designed tasks | **10 / 11 (90.9%)** |
| Raw Hurdle verdict breakdown | `10 pass`, `2 fail` (`1` designed baseline control + `1` real failure), `2 incomplete` (designed 1 KB cap), `2 unknown` (designed advisory-only) |
| Live agent turns / Claude Code tool calls | `86` turns, `69` tool calls, `1,418,816` input tokens, `21,659` output tokens, `883.8 s` cumulative cell wall time |
| Proxy HTTP reliability | `100 / 100 HTTP 200` (`0` errors: `85 × POST /v1/messages`, `8 × POST /v1/chat/completions`, `7 × GET /v1/models`) |
| `ingine-serve` V100 decode throughput (`105` logged completions) | **142.9 tok/s median** (`99.5` min, `187.3` max); prefill `5.593 s` median (`0.001–11.578 s`) |

## Serving Configuration & Test Environment

- **Inference host & GPU:** Quincy (`v100`), single `Tesla V100-PCIE-32GB` (`GPU 3`, UUID `GPU-30ab07ae-8f44-df0e-ce62-9b6b088f1d00`, `21,246 / 32,768 MiB` VRAM, `432 GiB` host RAM free). Zero GPU/RAM load placed on Devbox RTX PRO 6000 (`#1657`), Devbox RTX 3090, or MonkeyPC (`#1580`).
- **Switchboard job:** `job-1130160218-1db738` (`gpu-workboard` `gpu-20261201T000219Z-22000e3e`).
- **Binary:** `/mnt/storage16tb/atlas-ingine-1081-sm70/native/build-1081-sm70/apps/serve/ingine-serve` (`sha256: 4d9a415b180ebb088fd16b65800b92a84459588af6cb4633261d665d323f9414`).
- **Checkpoint:** `/mnt/nvme/models/Inkling-2-Mini-ingine` (`model_id: inkling-2-mini`, `Inkling2LoopForConditionalGeneration`, NVFP4, 3 loop passes).
- **Exact serve flags:** `--engine --host 127.0.0.1 --port 8014 --max-ctx 65536 --dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 --no-vision --no-audio --temperature 0 --model-id inkling-2-mini --log-level INFO`.
- **Harness & CLIs (Devbox CPU via SSH port forward `127.0.0.1:8014` -> `v100:8014`):** `togethercomputer/hurdle@0.5.0` (commit `acd0e7a59de153008021ab35ed83d65b99f34a13`), `claude` `2.1.333`, `codex` `0.172.0`, `node` `v26.12.1`.

## Per-Suite Summary

| Suite | Conc. | Runs | Verdicts | Designed Match | Pass-Designed | Wall Time | Turns | Tool Calls | Input Tok | Output Tok |
|---|---:|---:|---|---|---|---|---:|---:|---:|---:|
| `copy-message` | 1 | 1 | `1 pass` | `1/1` | `1/1` | `26.1 s` | 4 | 3 | 64,299 | 441 |
| `concurrency-smoke` | 3 | 3 | `3 pass` | `3/3` | `3/3` | `244.3 s` | 14 | 11 | 226,463 | 1,599 |
| `kitchen-sink` | 1 | 10 | `5 pass, 1 fail, 2 incomplete, 2 unknown` | `10/10` | `5/5` | `450.1 s` | 56 | 45 | 899,181 | 10,167 |
| `local-api` | 1 | 2 | `1 pass, 1 fail` | `1/2` | `1/2` | `163.4 s` | 12 | 10 | 228,873 | 9,452 |
| **Total** | — | **16** | **10 pass, 2 fail, 2 incomplete, 2 unknown** | **15/16** | **10/11** | **883.8 s** | **86** | **69** | **1,418,816** | **21,659** |

## Per-Task Breakdown

| Suite | Task | Condition | Verdict | Designed | Wall (s) | Turns | Tools | Input Tok | Output Tok | Checks (P/F/S) | Failure / Observation Category |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `copy-message` | `copy-message` | `baseline` | `pass` | `pass` | 26.1 | 4 | 3 | 64,299 | 441 | 3/0/0 | `none` |
| `concurrency-smoke` | `copy-alpha` | `baseline` | `pass` | `pass` | 70.3 | 4 | 3 | 64,352 | 501 | 3/0/0 | `none` |
| `concurrency-smoke` | `copy-beta` | `baseline` | `pass` | `pass` | 83.8 | 5 | 4 | 81,036 | 542 | 3/0/0 | `none` |
| `concurrency-smoke` | `copy-gamma` | `baseline` | `pass` | `pass` | 90.2 | 5 | 4 | 81,075 | 556 | 3/0/0 | `none` |
| `kitchen-sink` | `order-total` | `baseline` | `pass` | `pass` | 48.9 | 4 | 3 | 65,145 | 668 | 4/0/0 | `none` |
| `kitchen-sink` | `order-total` | `with-skill` | `pass` | `pass` | 23.5 | 4 | 3 | 55,105 | 566 | 4/0/0 | `none` |
| `kitchen-sink` | `release-notes` | `baseline` | `fail` | `fail` | 144.4 | 13 | 12 | 254,727 | 2,874 | 3/2/0 | `designed_baseline_missing_skill` |
| `kitchen-sink` | `release-notes` | `with-skill` | `pass` | `pass` | 48.3 | 8 | 6 | 100,487 | 1,750 | 5/0/0 | `none` (discovered & invoked `Skill` tool) |
| `kitchen-sink` | `fix-the-bug` | `baseline` | `pass` | `pass` | 26.6 | 4 | 3 | 65,085 | 382 | 7/0/0 | `none` (all 7 incl. advisory `one-line-reply`) |
| `kitchen-sink` | `fix-the-bug` | `with-skill` | `pass` | `pass` | 22.2 | 4 | 3 | 55,273 | 342 | 7/0/0 | `none` (all 7 incl. advisory `one-line-reply`) |
| `kitchen-sink` | `oversized-report` | `baseline` | `incomplete` | `incomplete` | 41.8 | 5 | 4 | 96,831 | 819 | 1/0/2 | `designed_artifact_size_cap` (>1024 B limit) |
| `kitchen-sink` | `oversized-report` | `with-skill` | `incomplete` | `incomplete` | 29.9 | 5 | 4 | 69,044 | 719 | 1/0/2 | `designed_artifact_size_cap` (>1024 B limit) |
| `kitchen-sink` | `summarize-notes` | `baseline` | `unknown` | `unknown` | 29.7 | 4 | 3 | 65,805 | 833 | 3/1/0 | `advisory_verbosity_over_120_words` (211 words) |
| `kitchen-sink` | `summarize-notes` | `with-skill` | `unknown` | `unknown` | 34.9 | 5 | 4 | 71,679 | 1,214 | 3/1/0 | `advisory_verbosity_over_120_words` (205 words) |
| `local-api` | `local-api-basic` | `baseline` | `fail` | `pass` | 38.6 | 5 | 4 | 82,933 | 1,146 | 4/1/0 | `thinking_budget_exhaustion_short_max_tokens` |
| `local-api` | `local-tool-calling-agent-loop` | `baseline` | `pass` | `pass` | 124.8 | 7 | 6 | 145,940 | 8,306 | 5/0/0 | `none` (2 parallel calls + chained 3rd call + final stop) |

## Failure Taxonomy & Concrete Engine / Harness Gradients

1. **`ingine-serve` Anthropic `/v1/messages` breaks direct Claude Code `2.1.333` (HTTP 400):**
   - Claude Code `2.1.333` sends inline `{"role": "system", "content": [...]}` entries inside `messages[]` on `POST /v1/messages?beta=true`.
   - `native/src/serve/anthropic.cpp:112` enforces `*role == "user" || *role == "assistant"` and returns HTTP `400 messages[1].role must be 'user' or 'assistant'`.
   - All `85 / 85` Claude Code turns hit this path. Folding inline `role: "system"` blocks into adjacent `user` content in `raw_logs/ingine_hurdle_proxy.py` resolved 100% of HTTP 400s (`85/85 HTTP 200`).
   - **Fix gradient:** Accept `role == "system"` inside `messages[]` in `native/src/serve/anthropic.cpp` (append to top-level `system` or emit/merge as a system/user turn).

2. **`ingine-serve` OpenAI `/v1/chat/completions` ignores Together-style `reasoning: {enabled: false}` (root cause of `local-api-basic` failure):**
   - `local-api-basic` sent `max_tokens: 64` without `enable_thinking: false`; `Inkling-2-Mini` spent all `64` tokens in `reasoning_content` and returned `content: ""` with `finish_reason: "length"`, failing `completion-shape` (4/5 checks passed; `model-matches-ingine` and `reply-reports-tokens` passed).
   - Controlled diagnostic probes (`raw_logs/probes_and_compat.json`, `max_tokens: 32`):
     - **Probe A (`"reasoning": {"enabled": false}`, exact Together/Hurdle upstream schema):** ignored; `32` tokens burned in `reasoning_content`, `content: ""`, `finish_reason: "length"`.
     - **Probe B (`"enable_thinking": false`):** honored; `26` completion tokens in `content`, `reasoning_content: null`, `finish_reason: "stop"`.
     - **Probe C (`"chat_template_kwargs": {"enable_thinking": false}`):** honored; identical `26`-token `content`, `cached_tokens: 27`, `finish_reason: "stop"`.
   - **Fix gradient:** Map `reasoning.enabled == false` (and `reasoning_effort == "none"`) to `enable_thinking = false` in `native/src/serve/openai.cpp`.

3. **Zero KV prefix-cache reuse on Claude Code `/v1/messages` turns despite 95%+ token overlap:**
   - Across `85 / 85` Anthropic `/v1/messages` turns (`prompt=13,367..25,910` tokens), `ingine-serve` logged `cached=0, recomputed=prompt, reuse=none` even while `render_reused` reached `13,285..23,971` tokens (`84–96%` exact rendered prefix overlap).
   - By contrast, the multi-turn OpenAI `/v1/chat/completions` loop inside `local-tool-calling-agent-loop` (`604 -> 817 -> 992` tokens) hit `reuse=checkpoint` on every turn (`cached=604` -> `ttft=0.190s`, `cached=817` -> `ttft=0.182s`, deterministic across two full runs).
   - Because Claude Code's ~16k-token system+tool prefix was recomputed from scratch on every turn (`ttft=4.6–9.5 s`), `release-notes` baseline burned `254,727` input tokens and `144.4 s` across `13` turns searching for an absent house-style file.
   - **Fix gradient:** Support partial-prefix / system+tools-boundary KV checkpoints for `/v1/messages` so turns matching `render_reused` restore the shared 13k–23k prefix instead of full recomputation (~5–10× TTFT reduction for Claude Code loops).

4. **`ingine-serve` lacks OpenAI `/v1/responses` required by Codex CLI `0.172.0`:**
   - Direct test with `codex exec ... -c 'model_providers.ingine.wire_api="chat"'` exited `1`: ``Error loading config.toml: `wire_api = "chat"` is no longer supported. How to fix: set `wire_api = "responses"` in your provider config.``
   - **Fix gradient:** Implementing `/v1/responses` in `ingine-serve` is required to run Codex `>=0.172` agents locally.

5. **Upstream `togethercomputer/hurdle@0.5.0` lacks local/custom base-URL flags:**
   - `harness/lib/agent-adapters/claude-code.mjs:13-24` strips `ANTHROPIC_BASE_URL`; `codex.mjs:6-33,234` strips `OPENAI_BASE_URL` and forces `--ignore-user-config`; `agent-readiness.mjs:66-97` hardcodes `https://api.{anthropic,openai,together}.com`.
   - To run Hurdle against local `ingine-serve` without touching any tracked repository, an explicit 8-line patch was applied strictly in `/tmp/hurdle_1652/hurdle-src/` (preserved verbatim in `raw_logs/hurdle_local_endpoint.patch`).

6. **Model behavior observations on `Inkling-2-Mini`:**
   - **Skill discovery & adherence (`release-notes`):** Baseline failed as designed (`13` turns, `11` `Bash` searches + `1` `Write`, `144.4 s`, missed codename `Kestrel` and sign-off). Under `with-skill`, `Inkling-2-Mini` immediately invoked Claude Code's `Skill` tool (`1` `Skill`, `4` `Bash`, `1` `Write`, `48.3 s`) and passed `5/5` checks verbatim (`# Hurdle 2.4.0 (Kestrel)` and `Shipped by the Hurdle crew.`).
   - **End-to-end tool-calling loop (`local-tool-calling-agent-loop`):** Passed `5/5` checks (`124.8 s`, `7` Claude Code turns). The agent wrote and executed a live 3-tool OpenAI-compatible script; on Turn 1 `Inkling-2-Mini` emitted `2` parallel calls (`lookup_inventory`, `estimate_shipping`) with valid JSON arguments (`finish_reason: "tool_calls"`), chained `create_support_ticket` on Turn 2 (`finish_reason: "tool_calls"`), and synthesized the final answer on Turn 3 (`finish_reason: "stop"`), reproducing bit-identically across both script executions at `temperature=0`.
   - **Verbosity on open-ended summaries (`summarize-notes`):** Both `baseline` (`211` words) and `with-skill` (`205` words) satisfied `uses-bullets` and `names-owners` (`Priya`, `Marco`, `Ana`) but exceeded the advisory `under-120-words` check (the prompt did not state a word cap).

## Non-Local / Cloud-Only Upstream Hurdle Tasks (Not Run Locally)

- `evals/together/tasks/gpu-clusters`: requires paid Together Cloud `/v1/compute/clusters` + `TOGETHER_API_KEY`.
- `evals/together/tasks/chat-app`: requires `/v1/images/generations` + `/v1/audio/transcriptions` + Together Cloud API (unsupported on text-only `ingine-serve`).
- `vision-bench`, `voice-agent`, `batch-job`, `finetune`: explicitly disabled upstream as catalogue-only in `evals/together/README.md`.

## Artifacts

- `summary.json` — Complete structured metrics, serving telemetry, failure taxonomy, and per-task check outputs.
- `per_task_results.csv` — Flat per-task metrics table.
- `raw_logs/proxy_traffic.jsonl` — All `100` HTTP request/response records through the observability proxy.
- `raw_logs/ingine_serve_quincy.log` — Full Quincy `journalctl` server log (`214` lines, `105` completions).
- `raw_logs/probes_and_compat.json` — Exact Probe A/B/C JSON responses and direct Claude Code / Codex / Hurdle compatibility records.
- `raw_logs/hurdle_local_endpoint.patch` & `raw_logs/ingine_hurdle_proxy.py` — Exact reproduction diff and compatibility shim.
- `raw_logs/runs/` — All `16` final Hurdle revision records (`revision_final.json`), full agent transcripts (`transcript.ndjson`), and captured workspace artifacts (`artifact__*`).
- `SHA256SUMS.txt` & `manifest.json` — Cryptographic SHA-256 verification manifest for all files in this directory.
