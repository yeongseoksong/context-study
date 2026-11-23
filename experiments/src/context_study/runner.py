"""LiteLLM runner: single call, resumable batch run, setup check.

Qwen3 + Ollama: think=False (else all 100 tokens go to <think> -> empty answer),
num_ctx=8192 (else Ollama silently truncates long prompts). check_setup() catches both.
Server URL: OLLAMA_API_BASE in experiments/.env (default http://localhost:11434).
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import litellm
from tqdm.auto import tqdm  # notebook: one widget bar per concurrent run_batch

from .litm import RESULTS_DIR, Instance, best_subspan_em, load_with_gold_at

litellm.drop_params = True
litellm.suppress_debug_info = True


async def call_llm(prompt: str, model: str, max_tokens: int = 100, **kw: Any) -> tuple[str, dict]:
    """Greedy decoding, as in the paper."""
    r = await litellm.acompletion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
        num_retries=3,
        timeout=60,
        **kw,
    )
    return r.choices[0].message.content or "", r.usage.model_dump()


def results_path(model: str) -> Path:
    return RESULTS_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.jsonl"


async def check_setup(model: str, **kw: Any) -> None:
    """Fail fast if answers come back empty (thinking on) or long prompts get truncated."""
    (i10,), (i30,) = load_with_gold_at(10, 0, limit=1), load_with_gold_at(30, 0, limit=1)
    (_, u10), (out, u30) = await asyncio.gather(call_llm(i10.prompt, model, **kw), call_llm(i30.prompt, model, **kw))
    ratio = u30["prompt_tokens"] / u10["prompt_tokens"]  # 30 docs should be ~3x 10 docs
    print(f"check_setup: 10docs={u10['prompt_tokens']}tok 30docs={u30['prompt_tokens']}tok ratio={ratio:.2f} out={out[:60]!r}")
    if not out.strip():
        raise RuntimeError("empty output -> thinking model? pass think=False")
    if ratio < 2.5:
        raise RuntimeError("long prompt truncated -> raise num_ctx")


async def run_batch(instances: list[Instance], model: str, out_path: Path | None = None, concurrency: int = 8, **kw: Any) -> Path:
    """Append one JSON line per instance. Rerun skips uids already answered without error."""
    out_path = out_path or results_path(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated last line after a crash
            if rec.get("error") is None:
                done.add(rec["uid"])
    todo = [i for i in instances if i.uid not in done]
    print(f"[{model}] {len(instances)} total, {len(instances) - len(todo)} cached, {len(todo)} to run -> {out_path}")

    sem = asyncio.Semaphore(concurrency)
    with out_path.open("a", encoding="utf-8") as f:

        async def one(inst: Instance) -> None:
            async with sem:
                try:
                    output, usage, err = *(await call_llm(inst.prompt, model, **kw)), None
                except Exception as e:  # recorded, not raised: one failure must not kill the run
                    output, usage, err = "", {}, f"{type(e).__name__}: {e}"
            rec = {
                "uid": inst.uid,
                "model": model,
                **{f"cond_{k}": v for k, v in inst.condition.items()},
                "question": inst.question,
                "answers": inst.answers,
                "output": output,
                "correct": None if err else best_subspan_em(output, inst.answers),
                "usage": usage,
                "error": err,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        await tqdm.gather(*(one(i) for i in todo), desc=model)
    return out_path
