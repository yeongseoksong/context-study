"""[실험 계층] 모델 호출과 서버 설정 점검 (LiteLLM). 결과 파일은 다루지 않는다.

Ollama 사용 시 주의 (check_setup()이 둘 다 잡아낸다):
- qwen3 계열은 think=False 필요. 안 끄면 100토큰을 전부 <think> 추론에 써서 빈 답이 나온다.
- num_ctx=8192 필요. 안 늘리면 Ollama가 긴 프롬프트를 경고 없이 잘라낸다 → 위치 실험이 무효가 됨.
서버 주소: 노트북 MODELS 의 모델별 api_base (예: http://localhost:11435/g5). 없으면 .env 의 OLLAMA_API_BASE.
"""

from __future__ import annotations

import asyncio
from typing import Any

import litellm

from .data import load_with_gold_at
from .task import build_prompt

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


async def check_setup(model: str, **kw: Any) -> None:
    """본 실험 전에 서버·모델 설정을 빠르게 점검한다. 문제가 있으면 바로 에러.

    문서 10개짜리와 30개짜리 프롬프트를 하나씩 보내서
    - 답이 비어 있으면 → thinking이 켜져 있음 (think=False 누락)
    - 30문서 프롬프트 토큰이 10문서의 2.5배 미만이면 → 긴 프롬프트가 잘림 (num_ctx 부족)
    """
    (i10,), (i30,) = load_with_gold_at(10, 0, limit=1), load_with_gold_at(30, 0, limit=1)
    (_, u10), (out, u30) = await asyncio.gather(
        call_llm(build_prompt(i10), model, **kw), call_llm(build_prompt(i30), model, **kw)
    )
    ratio = u30["prompt_tokens"] / u10["prompt_tokens"]  # 정상이면 약 3배
    print(f"check_setup: 10docs={u10['prompt_tokens']}tok 30docs={u30['prompt_tokens']}tok ratio={ratio:.2f} out={out[:60]!r}")
    if not out.strip():
        raise RuntimeError("empty output -> thinking model? pass think=False")
    if ratio < 2.5:
        raise RuntimeError("long prompt truncated -> raise num_ctx")
