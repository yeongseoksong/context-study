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


async def call_llm(
    prompt: str, model: str, max_tokens: int = 100, system: str | None = None, timeout: float = 60, **kw: Any
) -> tuple[str, dict]:
    """프롬프트 하나를 보내고 (답변, 토큰 사용량)을 돌려준다.

    논문과 같은 greedy 디코딩(temperature=0), 최대 100토큰. 실패하면 3번까지 재시도.
    system: 있으면 system 메시지로 앞에 붙임 (Llama-2 chat: task.LLAMA2_CHAT_SYSTEM_PROMPT, 논문과 동일).
    timeout: 요청당 제한(초). vLLM에 동시 요청을 많이 넣으면 서버 대기열 시간이 포함되므로 늘릴 것.
    kw 는 그대로 LiteLLM에 전달 (api_base, num_ctx, think 등).
    """
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    r = await litellm.acompletion(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
        num_retries=3,
        timeout=timeout,
        **kw,
    )
    return r.choices[0].message.content or "", r.usage.model_dump()


async def check_setup(model: str, long_docs: int = 30, **kw: Any) -> None:
    """본 실험 전에 서버·모델 설정을 빠르게 점검한다. 문제가 있으면 바로 에러.

    문서 10개짜리와 long_docs개짜리 프롬프트를 하나씩 보내서
    - 답이 비어 있으면 → thinking이 켜져 있음 (think=False 누락)
    - long_docs 프롬프트 토큰이 10문서의 (long_docs/10 × 0.83)배 미만이면 → 긴 프롬프트가 잘림 (num_ctx 부족)
    long_docs: 실험에서 쓰는 최대 문서 수 (Llama-2처럼 4k 모델은 30문서가 안 들어가므로 20).
    """
    (i10,), (il,) = load_with_gold_at(10, 0, limit=1), load_with_gold_at(long_docs, 0, limit=1)
    (_, u10), (out, ul) = await asyncio.gather(
        call_llm(build_prompt(i10), model, **kw), call_llm(build_prompt(il), model, **kw)
    )
    ratio = ul["prompt_tokens"] / u10["prompt_tokens"]  # 정상이면 약 long_docs/10 배
    print(f"check_setup [{model}]: 10docs={u10['prompt_tokens']}tok {long_docs}docs={ul['prompt_tokens']}tok "
          f"ratio={ratio:.2f} out={out[:60]!r}")
    if not out.strip():
        raise RuntimeError("empty output -> thinking model? pass think=False")
    if "<think>" in out:
        # 추론 내용이 답변에 섞이면 best_subspan_em 이 추론 속 단어로 정답 처리할 수 있음
        raise RuntimeError("output contains <think> -> disable thinking (vLLM: chat_template_kwargs enable_thinking=False)")
    if ratio < long_docs / 10 * 0.83:
        raise RuntimeError("long prompt truncated -> raise num_ctx")
