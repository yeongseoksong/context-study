# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reproduction of *Lost in the Middle* (Liu et al., 2023) multi-document QA. Immediate goal: confirm the U-shaped accuracy-vs-gold-position curve. Planned follow-ups (not built yet): two gold docs, a doc asserting a wrong answer, and answer evidence spread across a multi-hop chain of docs. The user communicates in Korean.

## Layout and data flow

```
experiments/            uv project (Python 3.12) — the ONLY Python code. .env lives here.
  src/context_study/    reusable primitives only: litm.py, runner.py, analysis.py
  jupyter/              where experiments are configured and run
data/raw/litm/          sparse clone of github.com/nelson-liu/lost-in-the-middle (gitignored, 245MB)
results/litm/<model>.jsonl   raw model outputs — source of truth + resume cache (committed)
results/summary/litm.json    small aggregate written by export_summary() — the contract for a future review web page
```

- A review web page is planned but its stack is undecided. It must read only `results/summary/*.json`, never the raw JSONL.
- Re-fetch data: `git clone --depth 1 --filter=blob:none --sparse https://github.com/nelson-liu/lost-in-the-middle.git data/raw/litm && git -C data/raw/litm sparse-checkout set qa_data src/lost_in_the_middle/prompts`

## Where code goes

- `src/` holds building blocks only: data loading (`load_with_gold_at`), prompt, metric, `call_llm`, `run_batch`, `check_setup`, analysis/export.
- Experiment configuration lives in the notebook, not in `src/`: which conditions, positions, `LIMIT`, `SEED`, model kwargs, and how closed-book/oracle instances are derived. The user explicitly moved builder functions and the CLI out of `src/`; don't add them back. Repeatable runs will later go in a `scripts/` folder that calls the same `src/` functions.
- A new experiment means building a new `list[Instance]` in the notebook. `run_batch` and `analysis` are reused unchanged.

## Invariants that are easy to break

- **uid and `condition` keys are the resume cache.** `run_batch` skips uids already answered without error. Formats: `litm/n{N}_g{pos}/{q_idx}`, `litm/closedbook/{q_idx}`, `litm/oracle/{q_idx}`. Closed-book and oracle conditions carry `mode`; sweep rows don't (analysis uses `cond_mode` NaN to mean sweep). Changing these silently re-runs everything or mixes conditions.
- **`load_with_gold_at` builds every position from the `gold_at_0` file.** It moves the gold doc into the distractor list. This was verified identical to the paper's `gold_at_K` files for all published positions, and it also allows positions the paper never released.
- **Same `seed` gives the same questions** at every position and condition. Comparisons rely on this.
- **Indexing:** `gold_pos` is 0-indexed in code and JSONL. The prompt (`Document [k]`), plots, `accuracy_by_condition` labels, and `summary/litm.json` are 1-indexed, like the paper.
- **Prompt, document format, and `best_subspan_em` are verbatim from the paper repo.** Decoding is greedy with `max_tokens=100` (paper: `--max-new-tokens 100`). Don't change these if results should stay comparable.
- **Errors don't stop a run:** a failed call is appended with `error` set. `load_results` drops errored rows and keeps the last success per (model, uid), so rerunning the same cell retries only the failures.

## Model/serving gotchas (verified)

- **Ollama prefix:** use `ollama_chat/<model>`, not `ollama/`; only the former applies the chat template and passes `think`.
- **Qwen3 thinking:** needs `think=False`. Otherwise all 100 tokens go to reasoning and the answer is `""`.
- **Ollama context:** needs `num_ctx=8192`. Otherwise Ollama silently truncates long prompts (a 30-doc prompt dropped from 4787 to 2050 tokens), which invalidates a position experiment.
- **`check_setup(model, **kw)`** catches both problems: empty output, and a 30-doc/10-doc prompt-token ratio below 2.5. Run it before any batch on a new model or server.
- **Server URL:** lab server runs one Ollama container per GPU behind a Caddy router on port 22222 that routes by path prefix `/g5`, `/g6`, `/g7` (`server/docker-compose.yaml`, `server/Caddyfile`). `scripts/tunnel.sh` maps it to local 11435. The notebook `MODELS` dict maps each model to its `api_base`, which overrides `OLLAMA_API_BASE` in `experiments/.env`. Keep the three in sync. The user mentioned a lab model `gyro-Gyro-S` served by "Strata" (unknown framework). If it is OpenAI-compatible, use `openai/<id>` with `api_base`. Disable thinking there via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`, not `think`.
- **Concurrency:** keep `CONCURRENCY` at or below the server's `OLLAMA_NUM_PARALLEL`. Locally use 1, since there is no gain from parallel requests.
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
  This hits the lab server through the tunnel (`api_base` per model in `MODELS`), so start `scripts/tunnel.sh` first.
- Notebook cells use top-level `await` (no `asyncio.run`) and `%autoreload 2`.
