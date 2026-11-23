"""[실험 계층] 배치 실행: 문항들을 모델에 보내고(llm) → 채점하고(task) → 결과 파일에 기록(store). 조율만 한다."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm  # 노트북에서는 모델마다 진행 막대가 따로 표시됨

from .data import Instance
from .llm import call_llm
from .store import append_record, completed_uids, make_record, results_path
from .task import best_subspan_em, build_prompt


async def run_batch(
    instances: list[Instance],
    model: str,
    out_path: Path | None = None,
    concurrency: int = 8,
    position: int | None = None,
    **kw: Any,
) -> Path:
    """문항들을 모델에 보내고, 답할 때마다 결과 파일에 한 줄씩 덧붙인다.

    - 이어서 실행: 결과 파일에 이미 '에러 없이' 답한 uid는 건너뛴다. 중간에 끊겨도 같은 호출을 다시 하면
      남은 문항과 실패한 문항만 돈다.
    - 에러가 나도 멈추지 않는다: 실패한 호출은 error 필드를 채워 기록하고 다음 문항으로 넘어간다.
    - concurrency: 이 모델에 동시에 보내는 요청 수. 서버 OLLAMA_NUM_PARALLEL 이하로.
    - position: 터미널에서 여러 모델을 동시에 돌릴 때 진행 막대를 몇 번째 줄에 그릴지 (0, 1, 2 ...).
      안 주면 막대들이 한 줄에서 서로 덮어쓴다. 노트북에서는 무시해도 됨.
    - kw: call_llm 으로 그대로 전달 (api_base, num_ctx, think 등).
    """
    out_path = out_path or results_path(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = completed_uids(out_path)
    todo = [i for i in instances if i.uid not in done]
    print(f"[{model}] {len(instances)} total, {len(instances) - len(todo)} cached, {len(todo)} to run -> {out_path}")

    sem = asyncio.Semaphore(concurrency)  # 동시에 최대 concurrency개 요청
    with out_path.open("a", encoding="utf-8") as f:

        async def one(inst: Instance) -> None:
            async with sem:
                try:
                    output, usage = await call_llm(build_prompt(inst), model, **kw)
                    err, correct = None, best_subspan_em(output, inst.answers)
                except Exception as e:  # 예외를 올리지 않고 기록만: 한 문항 실패로 전체 실행이 죽지 않게
                    output, usage, err, correct = "", {}, f"{type(e).__name__}: {e}", None
            append_record(f, make_record(inst, model, output, usage, err, correct))

        await tqdm.gather(*(one(i) for i in todo), desc=model, position=position, dynamic_ncols=True)
    return out_path
