# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reproduction of *Lost in the Middle* (Liu et al., 2023) multi-document QA. Immediate goal: confirm the U-shaped accuracy-vs-gold-position curve. Planned follow-ups (not built yet): two gold docs, a doc asserting a wrong answer, and answer evidence spread across a multi-hop chain of docs. The user communicates in Korean.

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
    02_u_curve_current_models.ipynb   main experiment: 3 models × 20 docs × all 20 gold positions + closed-book/oracle → u_shape_test
    01_reproduce_litm.ipynb           pick-and-run conditions (10/30 docs, paper positions)
experiments/scripts/tunnel.sh       SSH tunnel to the lab server (required for every model call from a PC)
experiments/scripts/run_u_curve.py  script copy of notebook 02 (user asked for the duplicate) for unattended runs on
                        the server, from experiments/: `uv run python scripts/run_u_curve.py --api http://localhost:22222`.
                        Same uids/results files as the notebook. Keep its config in sync with notebook 02.
server/                 lab server docker-compose.yaml + Caddyfile (deployed copy lives at ~/compose on the server)
data/raw/litm/          sparse clone of github.com/nelson-liu/lost-in-the-middle (gitignored, 245MB)
results/litm/<model>.jsonl   raw model outputs — source of truth + resume cache (committed)
results/summary/litm.json    small aggregate written by export_summary() — the contract for a future review web page
```

- A review web page is planned but its stack is undecided. It must read only `results/summary/*.json`, never the raw JSONL.
- Re-fetch data: `git clone --depth 1 --filter=blob:none --sparse https://github.com/nelson-liu/lost-in-the-middle.git data/raw/litm && git -C data/raw/litm sparse-checkout set qa_data src/lost_in_the_middle/prompts`

## Where code goes

- `src/` holds building blocks only, and the user wants them kept separated by role (data / experiment / results layers, see Layout). Put new code in the module for its layer; don't let a lower layer import a higher one (e.g. `data`/`task` must not import `llm`/`store`), and keep file I/O out of `analysis.py`. The jsonl record schema lives only in `store.make_record`.
- `Instance` is data only; the prompt string comes from `task.build_prompt(inst)` (there is no `inst.prompt`).
- Experiment configuration lives in the notebook, not in `src/`: which conditions, positions, `LIMIT`, `SEED`, model kwargs, and how closed-book/oracle instances are derived. The user explicitly moved builder functions and the CLI out of `src/`; don't add them back. Scripts live in `experiments/scripts/` (inside the uv project): repeatable runs that call the same `src/` functions, plus shell helpers like `tunnel.sh`.
- A new experiment means building a new `list[Instance]` in the notebook. `run_batch` and `analysis` are reused unchanged.

## Invariants that are easy to break

- **uid and `condition` keys are the resume cache.** `run_batch` skips uids already answered without error. Formats: `litm/n{N}_g{pos}/{q_idx}`, `litm/closedbook/{q_idx}`, `litm/oracle/{q_idx}`. Closed-book and oracle conditions carry `mode`; sweep rows don't (analysis uses `cond_mode` NaN to mean sweep). Changing these silently re-runs everything or mixes conditions.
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
- **Server layout:** one Ollama container per GPU (5/6/7), one model each (`OLLAMA_MAX_LOADED_MODELS=1`), behind a Caddy router on 22222 that routes by path prefix and strips it:
  ```
  /g5 → ollama-g5 (GPU5) llama3.1:8b    /g6 → ollama-g6 (GPU6) qwen3:8b    /g7 → ollama-g7 (GPU7) gemma2:9b
  ```
  The notebook `MODELS` dict maps model → `api_base` (`http://localhost:11435/g5` …); it overrides `OLLAMA_API_BASE` in `.env`. A `warmup` compose service preloads each model with `num_ctx=8192` on `compose up`. When changing models or GPUs, update **all three together**: `server/docker-compose.yaml` (service + warmup `PRELOAD`), `server/Caddyfile`, and `MODELS` in every notebook. Sending a model to the wrong prefix evicts that GPU's model and reloads.
- **Server compose is the source of truth in `server/`.** Deploy with `scp -P 1022 server/docker-compose.yaml server/Caddyfile <user>@223.194.92.152:~/compose/` then `docker compose up -d --remove-orphans` there. The server is shared with other lab members; don't take more GPUs without asking the user.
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
  sed 's/LIMIT = 100 /LIMIT = 2 /' jupyter/01_reproduce_litm.ipynb > /tmp/nb.ipynb
  MPLBACKEND=Agg uv run jupyter nbconvert --to notebook --execute /tmp/nb.ipynb --output /tmp/nb_out.ipynb
  ```
  This hits the lab server through the tunnel (`api_base` per model in `MODELS`), so start `experiments/scripts/tunnel.sh` first.
- Notebook cells use top-level `await` (no `asyncio.run`) and `%autoreload 2`.
