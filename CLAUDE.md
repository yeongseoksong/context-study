# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reproduction of *Lost in the Middle* (Liu et al., 2023) multi-document QA. The U-curve is reproduced on NQ (Llama-2-13b-chat, 1000 questions). Follow-ups: (A) two gold docs = MuSiQue 2-hop with the hop paragraphs placed separately (`musique2hop_split`, built); (C) evidence spread across a multi-hop chain of docs: MuSiQue 3-hop with the 6 permutations of slots {1,10,20} (`musique3hop_split`), which separates answer-doc position from reasoning order. Results so far are written up in `doc/results.md`. A wrong-answer-doc experiment was dropped from the plan. The user communicates in Korean.

## Layout and data flow

```
experiments/            uv project (Python 3.12) — the ONLY Python code. .env lives here.
  src/context_study/    reusable primitives only, split by layer (imports flow one way, top → bottom):
    paths.py              paths (QA_DIR, RESULTS_DIR, SUMMARY_PATH); imports nothing
    data.py   task.py     data layer: Instance + load_with_gold_at / build_prompt + best_subspan_em (paper-verbatim)
    llm.py    runner.py   experiment layer: call_llm + check_setup / run_batch (orchestrates llm → task → store)
    store.py              results layer: jsonl record format, results_path, completed_uids, load_results
    analysis.py           results layer: pure DataFrame aggregation + u_shape_test (no file I/O)
    report.py             results layer: plot_u_curve, export_summary
  jupyter/              where experiments are configured and run
    02_u_curve.ipynb      main experiment, same as scripts/run.py: imports the harness and run.py registry; pick DATASET/MODEL_NAMES/LIMIT
    01_explore.ipynb      look at an instance, the exact messages sent (incl. system prompt), and one model call
experiments/scripts/tunnel.sh       SSH tunnel to the lab server (required for every model call from a PC)
experiments/scripts/       repeatable runs for unattended use on the server. Swap only the dataset and the model:
  harness.py              the interface plus shared run/analyze/CLI. `Dataset` (name, max_docs, build(limit),
                          analyze(df)) and `Model` (resolve(api) -> ModelRun(litellm model, kw, concurrency)).
                          Implementations: `UCurve` (closed-book + oracle + position sweep, same uids as before),
                          `Ollama`, `Vllm` (model id read from /v1/models, so the results file is separate per weight source).
                          Questions the server rejects for context overflow are excluded at every condition and not resent.
  status.py               progress per dataset × results file; use it to update the README experiment table.
  run.py                  entry point plus registry (DATASETS, MODELS). A new experiment or model means a new entry here.
                          From experiments/: `uv run python scripts/run.py --api http://localhost:22222 [--dataset 20docs]
                          [--models llama2-13b-chat ...] [--limit N] [--analyze-only]`. Notebook 02 uses the same registry, so there is nothing to keep in sync.
server/                 lab server docker-compose.yaml + Caddyfile (the server runs them from its git clone: /raid/session/ys/context-study/server)
data/raw/litm/          sparse clone of github.com/nelson-liu/lost-in-the-middle (gitignored, 245MB)
data/musique/           MuSiQue answerable dev (committed). musique_1answer.jsonl = all 2417 questions with each question's
                        supporting paragraphs merged into ONE paragraph ("[Source k: title]\n text" blocks, title "A | B").
                        musique_2hop.jsonl (1252) / musique_3hop.jsonl (760 = 3hop1 chain + 3hop2 merge), made by
                        scripts/make_musique_hops.py. Line number = q_idx, so never reorder these files.
results/litm/<model>.jsonl   raw model outputs — source of truth + resume cache (committed)
results/summary/litm.json    small aggregate written by export_summary() — the contract for a future review web page
```

- A review web page is planned but its stack is undecided. It must read only `results/summary/*.json`, never the raw JSONL.
- Re-fetch data: `git clone --depth 1 --filter=blob:none --sparse https://github.com/nelson-liu/lost-in-the-middle.git data/raw/litm && git -C data/raw/litm sparse-checkout set qa_data src/lost_in_the_middle/prompts`

## Where code goes

- `src/` holds building blocks only, and the user wants them kept separated by role (data / experiment / results layers, see Layout). Put new code in the module for its layer; don't let a lower layer import a higher one (e.g. `data`/`task` must not import `llm`/`store`), and keep file I/O out of `analysis.py`. The jsonl record schema lives only in `store.make_record`.
- `Instance` is data only; the prompt string comes from `task.build_prompt(inst)` (there is no `inst.prompt`).
- Experiment configuration lives in `scripts/run.py` (DATASETS/MODELS registry) and the notebooks' settings cell, not in `src/`: which conditions, positions, `LIMIT`, `SEED`, model kwargs, and how closed-book/oracle instances are derived. The user explicitly moved builder functions and the CLI out of `src/`; don't add them back. Scripts live in `experiments/scripts/` (inside the uv project): repeatable runs that call the same `src/` functions, plus shell helpers like `tunnel.sh`.
- A new experiment means a new `harness.Dataset` (its `build()` returns the `list[Instance]`) registered in `run.py`. `run_batch` and `analysis` are reused unchanged.

## Invariants that are easy to break

- **uid and `condition` keys are the resume cache.** `run_batch` skips uids already answered without error. Formats: `litm/n{N}_g{pos}/{q_idx}`, `litm/closedbook/{q_idx}`, `litm/oracle/{q_idx}`. The prefix is `UCurve.source` (`litm` = NQ; `musique{h}hop` = MuSiQue h-hop with the hop paragraphs merged into one doc, `n{20-h+1}`, q_idx = line number in `musique_{h}hop.jsonl`; rows whose original MuSiQue had fewer than 20 paragraphs are skipped). `SplitGold(hops, placements)` (datasets `musique{h}hop_split`) puts each hop paragraph at its own position in 20 docs: `musique{h}hop_split/n20_g{hop1}_{hop2}[_{hop3}]/{q_idx}` with `gold_pos`/`gold_pos2`/`gold_pos3` = hop1/hop2/hop3, plus `musique{h}hop_split/oracle/{q_idx}` (gold docs only, hop order) and `.../oracle_rev/{q_idx}` (reversed); it reuses `musique{h}hop/closedbook/{q_idx}`. 3-hop conditions carry `hop_type` (`3hop1`/`3hop2`); 2-hop ones don't (kept identical to records already written). All datasets share `results/litm/<model>.jsonl`; `accuracy_summary_rows` splits them by the uid prefix (`dataset` field). Closed-book and oracle conditions carry `mode` (`closedbook`/`oracle`/`oracle_rev`); sweep rows don't (analysis uses `cond_mode` NaN to mean sweep). Changing these silently re-runs everything or mixes conditions.
- **`load_with_gold_at` builds every position from the `gold_at_0` file.** It moves the gold doc into the distractor list. This was verified identical to the paper's `gold_at_K` files for all published positions, and it also allows positions the paper never released.
- **Same `seed` gives the same questions** at every position and condition. Comparisons rely on this.
- **Indexing:** `gold_pos` is 0-indexed in code and JSONL. The prompt (`Document [k]`), plots, `accuracy_by_condition` labels, and `summary/litm.json` are 1-indexed, like the paper.
- **Prompt, document format, and `best_subspan_em` are verbatim from the paper repo.** Decoding is greedy with `max_tokens=100` (paper: `--max-new-tokens 100`). Don't change these if results should stay comparable.
- **`u_shape_test` pairs by question.** It pivots on `cond_q_idx`, so it relies on the same-seed invariant above. Middle = swept positions in the middle third; U-shape = both primacy and recency bootstrap CI lower bounds > 0.
- **Errors don't stop a run:** a failed call is appended with `error` set. `load_results` drops errored rows and keeps the last success per (model, uid), so rerunning the same cell retries only the failures.

## Model/serving gotchas (verified)

- **Ollama prefix:** use `ollama_chat/<model>`, not `ollama/`; only the former applies the chat template and passes `think`.
- **Qwen3 thinking:** needs `think=False`. Otherwise all 100 tokens go to reasoning and the answer is `""`.
- **Ollama context:** needs `num_ctx=8192`. Otherwise Ollama silently truncates long prompts (a 30-doc prompt dropped from 4787 to 2050 tokens), which invalidates a position experiment.
- **`check_setup(model, **kw)`** catches both problems: empty output, and a 30-doc/10-doc prompt-token ratio below 2.5. Run it before any batch on a new model or server.
- **Lab server needs an SSH tunnel.** Server `223.194.92.152`, SSH port 1022. Its ports are closed to the outside, so every model call goes through `experiments/scripts/tunnel.sh` (local 11435 → server 22222). It asks for a password, so Claude can't start it; ask the user. `Connection refused`/timeouts and empty `curl localhost:11435/g5/api/ps` mean the tunnel is down, not a code bug.
- **Server layout (vLLM only; Ollama was removed from compose):** every model family uses GPUs 0, 1, 2, 5, 6, 7, so only one compose profile runs at a time; a plain `docker compose up -d` starts only Caddy. Switch with `docker compose --profile <old> down && docker compose --profile <new> up -d && docker compose restart caddy` (commands at the top of `server/docker-compose.yaml`). All vLLM 0.8.5, fp16, no client system prompt unless noted:
  - profile `llama31`: six `meta-llama/Llama-3.1-8B-Instruct`, one per GPU, `--max-model-len 8192` (`MODELS["llama3.1-8b-instruct"]`, `concurrency=60`). Done: all five datasets.
  - profile `llama2`: three `Llama-2-13b-chat-hf`, tensor parallel 2 on NVLink pairs 0+1, 2+6, 5+7, `--max-model-len 4096`, with the paper's Llama-2 default system prompt. Done: all five datasets.
  - profile `qwen` (current, since 2026-12-08): three `Qwen/Qwen2.5-7B-Instruct` (GPU 0, 1, 2) and three `Qwen/Qwen3-8B` (GPU 5, 6, 7) running at the same time, `--max-model-len 8192`. They are an old/new generation pair in a second family, mirroring Llama-2 → Llama-3.1. Qwen3 needs thinking off: `Vllm(extra_body={"chat_template_kwargs": {"enable_thinking": False}})`; `check_setup` fails on empty output or `<think>` in the output. The Qwen2.5 template inserts "You are Qwen, created by Alibaba Cloud..." when no system message is sent. Both were trained in bf16, so check smoke-test outputs for garbage under fp16.
  A Caddy router (`llm-router`) on 22222 strips the path prefix and balances with `least_conn`:
  ```
  /llama31 → vllm-llama31-a…f      served-model-name: llama3.1-8b-instruct  (profile llama31)
  /llama2  → vllm-llama2-a/b/c     served-model-name: llama2-13b-chat       (profile llama2)
  /qwen25  → vllm-qwen25-a/b/c     served-model-name: qwen2.5-7b-instruct   (profile qwen)
  /qwen3   → vllm-qwen3-a/b/c      served-model-name: qwen3-8b              (profile qwen)
  ```
  Llama 4 (Scout ~109B MoE) and 70B models don't fit: fp16 weights exceed the 192GB of usable V100s, and fast quantized kernels need newer GPUs. GPUs 3 and 4 are used by another lab member; don't use them. On V100, vLLM 0.8.5 falls back to the V0 engine with XFormers. Built-in replicas (`--data-parallel-size`) therefore don't work, which is why each model runs as several containers. The latest vLLM reportedly dropped sm_70, and the driver is 550 (CUDA 12.4), so the 1Cat-vLLM fork (needs CUDA 12.8) can't run either. The Llama models are gated on Hugging Face: the account behind `HF_TOKEN` in `server/.env` must have accepted each model's license (`meta-llama/Llama-3.1-8B-Instruct`, `meta-llama/Llama-2-13b-chat-hf`). The Qwen models are not gated. compose reads `.env` from the directory it runs in, so a second clone needs its own copy (a missing token shows up as a 401 GatedRepoError). Its built-in chat template renders exactly the paper's `format_chat_prompt()` string. Don't use the `NousResearch` mirror: it has no chat template, so vLLM returns 400 on chat requests. The paper's Llama-2 script (`data/raw/litm/scripts/get_qa_responses_from_llama_2.py`) used vLLM and the Llama-2 default system prompt (`<s>[INST] <<SYS>>…`), and skipped prompts over 4096 tokens. Earlier Ollama results (`results/litm/ollama_chat_*.jsonl`) stay as they are, but the notebooks' `/g5 /g6 /g7` routes no longer exist on the server.
- **Server compose is the source of truth in `server/`.** The server runs compose straight from its git clone at `/raid/session/ys/context-study/server`. Deploy: push, then on the server `cd /raid/session/ys/context-study && git pull && cd server && docker compose up -d --remove-orphans && docker compose restart caddy`. The restart is needed because the Caddyfile is a bind-mounted file, so compose doesn't recreate caddy on a content-only change. The compose file pins `name: compose` so that any directory takes over the existing containers. The old `~/compose` / `/raid/session/ys/compose` copy was deleted. Secrets (`HF_TOKEN`, `VLLM_MODEL`) go in `server/.env` on the server (gitignored). While an experiment runs, start only new services by name (e.g. `docker compose up -d vllm-llama2-c`) so nothing else is recreated. The server is shared with other lab members; don't take more GPUs without asking the user.
- **Stale kernel env:** `load_dotenv` doesn't override variables already set, so after editing `.env` the notebook kernel must be restarted.
- **Other lab model:** the user mentioned a lab model `gyro-Gyro-S` served by "Strata" (unknown framework). If it is OpenAI-compatible, use `openai/<id>` with `api_base`. Disable thinking there via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`, not `think`.
- **Concurrency:** `CONCURRENCY` is per model (models run concurrently via `asyncio.gather` over `run_batch`); keep it at or below the server's `OLLAMA_NUM_PARALLEL` (currently 4 in `server/docker-compose.yaml`). Locally use 1, since there is no gain from parallel requests.
- **Local Ollama aliases:** `gpt-4o-mini:latest` and `gpt-5-mini:latest` are aliases of `qwen3:8b` (same ID). They are not OpenAI models.
- **Verbose outputs:** Qwen3 often hits the 100-token cap. Inspection showed the answer is in the first sentence, so the cap doesn't change scores.

## Commands

All Python commands run from `experiments/`:

```bash
cd experiments && uv sync                  # creates experiments/.venv (incl. jupyter dev deps)
uv run jupyter lab jupyter/                # or VS Code: .vscode/settings.json points at experiments/.venv
```

- There are no tests or linter configured.
- To verify changes end to end, execute a copy of the notebook with `LIMIT` shrunk. Results are cached by uid, so repeat runs are cheap.
  ```bash
  sed 's/LIMIT = 100 /LIMIT = 2 /' jupyter/02_u_curve.ipynb > /tmp/nb.ipynb   # or: uv run python scripts/run.py --limit 2
  MPLBACKEND=Agg uv run jupyter nbconvert --to notebook --execute /tmp/nb.ipynb --output /tmp/nb_out.ipynb
  ```
  This hits the lab server through the tunnel (`api_base` per model in `MODELS`), so start `experiments/scripts/tunnel.sh` first.
- Notebook cells use top-level `await` (no `asyncio.run`) and `%autoreload 2`.
