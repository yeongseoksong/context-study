"""LiteLLM으로 모델 호출: 단일 호출, 이어서 실행 가능한(resumable) 배치 실행, 서버 설정 점검.

Ollama 사용 시 주의 (check_setup()이 둘 다 잡아낸다):
- qwen3 계열은 think=False 필요. 안 끄면 100토큰을 전부 <think> 추론에 써서 빈 답이 나온다.
- num_ctx=8192 필요. 안 늘리면 Ollama가 긴 프롬프트를 경고 없이 잘라낸다 → 위치 실험이 무효가 됨.
서버 주소: 노트북 MODELS 의 모델별 api_base (예: http://localhost:11435/g5). 없으면 .env 의 OLLAMA_API_BASE.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import litellm
from tqdm.auto import tqdm  # 노트북에서는 모델마다 진행 막대가 따로 표시됨

from .litm import RESULTS_DIR, Instance, best_subspan_em, load_with_gold_at

litellm.drop_params = True  # 모델이 지원하지 않는 인자는 에러 대신 무시
litellm.suppress_debug_info = True


async def call_llm(prompt: str, model: str, max_tokens: int = 100, **kw: Any) -> tuple[str, dict]:
    """프롬프트 하나를 보내고 (답변, 토큰 사용량)을 돌려준다.

    논문과 같은 greedy 디코딩(temperature=0), 최대 100토큰. 실패하면 3번까지 재시도, 요청당 60초 제한.
    kw 는 그대로 LiteLLM에 전달 (api_base, num_ctx, think 등).
    """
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
    """모델별 결과 파일 경로. 예: ollama_chat/qwen3:8b → results/litm/ollama_chat_qwen3_8b.jsonl"""
    return RESULTS_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.jsonl"


async def check_setup(model: str, **kw: Any) -> None:
    """본 실험 전에 서버·모델 설정을 빠르게 점검한다. 문제가 있으면 바로 에러.

    문서 10개짜리와 30개짜리 프롬프트를 하나씩 보내서
    - 답이 비어 있으면 → thinking이 켜져 있음 (think=False 누락)
    - 30문서 프롬프트 토큰이 10문서의 2.5배 미만이면 → 긴 프롬프트가 잘림 (num_ctx 부족)
    """
    (i10,), (i30,) = load_with_gold_at(10, 0, limit=1), load_with_gold_at(30, 0, limit=1)
    (_, u10), (out, u30) = await asyncio.gather(call_llm(i10.prompt, model, **kw), call_llm(i30.prompt, model, **kw))
    ratio = u30["prompt_tokens"] / u10["prompt_tokens"]  # 정상이면 약 3배
    print(f"check_setup: 10docs={u10['prompt_tokens']}tok 30docs={u30['prompt_tokens']}tok ratio={ratio:.2f} out={out[:60]!r}")
    if not out.strip():
        raise RuntimeError("empty output -> thinking model? pass think=False")
    if ratio < 2.5:
        raise RuntimeError("long prompt truncated -> raise num_ctx")


async def run_batch(instances: list[Instance], model: str, out_path: Path | None = None, concurrency: int = 8, **kw: Any) -> Path:
    """문항들을 모델에 보내고, 답할 때마다 결과 파일에 한 줄(JSON)씩 덧붙인다.

    - 이어서 실행: 결과 파일에 이미 '에러 없이' 답한 uid는 건너뛴다. 중간에 끊겨도 같은 호출을 다시 하면
      남은 문항과 실패한 문항만 돈다.
    - 에러가 나도 멈추지 않는다: 실패한 호출은 error 필드를 채워 기록하고 다음 문항으로 넘어간다.
    - concurrency: 이 모델에 동시에 보내는 요청 수. 서버 OLLAMA_NUM_PARALLEL 이하로.
    """
    out_path = out_path or results_path(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) 이미 성공한 uid 수집 (resume 캐시)
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # 비정상 종료로 마지막 줄이 잘린 경우
            if rec.get("error") is None:
                done.add(rec["uid"])
    todo = [i for i in instances if i.uid not in done]
    print(f"[{model}] {len(instances)} total, {len(instances) - len(todo)} cached, {len(todo)} to run -> {out_path}")

    # 2) 남은 문항을 동시에 최대 concurrency개씩 호출
    sem = asyncio.Semaphore(concurrency)
    with out_path.open("a", encoding="utf-8") as f:

        async def one(inst: Instance) -> None:
            async with sem:
                try:
                    output, usage, err = *(await call_llm(inst.prompt, model, **kw)), None
                except Exception as e:  # 예외를 올리지 않고 기록만: 한 문항 실패로 전체 실행이 죽지 않게
                    output, usage, err = "", {}, f"{type(e).__name__}: {e}"
            rec = {
                "uid": inst.uid,
                "model": model,
                **{f"cond_{k}": v for k, v in inst.condition.items()},  # 조건 → cond_n_docs, cond_gold_pos ...
                "question": inst.question,
                "answers": inst.answers,
                "output": output,
                "correct": None if err else best_subspan_em(output, inst.answers),  # 1.0 정답 / 0.0 오답
                "usage": usage,
                "error": err,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()  # 한 줄마다 바로 디스크에 → 중간에 끊겨도 답한 만큼은 남는다

        await tqdm.gather(*(one(i) for i in todo), desc=model)
    return out_path
