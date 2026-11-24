"""[결과 계층] 결과 파일(results/litm/<model>.jsonl) 읽기·쓰기. jsonl 형식과 이어서 실행 규칙은 여기에만 있다.

한 줄 = 문항 하나의 결과:
  {uid, model, cond_n_docs, cond_gold_pos, cond_q_idx, [cond_mode], question, answers,
   output, correct (1.0/0.0, 에러면 null), usage, error (성공이면 null)}
- 에러 없이 기록된 uid는 '완료'로 보고 재실행 때 건너뛴다.
- 실패한 호출도 error를 채워 기록한다. 재실행으로 성공하면 같은 uid의 줄이 뒤에 하나 더 붙는다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import IO, Any

import pandas as pd

from .data import Instance
from .paths import RESULTS_DIR


def results_path(model: str) -> Path:
    """모델별 결과 파일 경로. 예: ollama_chat/qwen3:8b → results/litm/ollama_chat_qwen3_8b.jsonl"""
    return RESULTS_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.jsonl"


def completed_uids(path: Path) -> set[str]:
    """결과 파일에서 에러 없이 끝난 uid 집합 (resume 캐시). 파일이 없으면 빈 집합."""
    done: set[str] = set()
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # 비정상 종료로 마지막 줄이 잘린 경우
            if rec.get("error") is None:
                done.add(rec["uid"])
    return done


def failed_uids(path: Path) -> dict[str, str]:
    """한 번도 성공하지 못한 uid → 마지막 에러 메시지. (예: vLLM 컨텍스트 초과로 거절된 문항 찾기)"""
    last_err: dict[str, str] = {}
    ok: set[str] = set()
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error") is None:
                ok.add(rec["uid"])
            else:
                last_err[rec["uid"]] = rec["error"]
    return {u: e for u, e in last_err.items() if u not in ok}


def make_record(inst: Instance, model: str, output: str, usage: dict, error: str | None, correct: float | None) -> dict[str, Any]:
    """결과 한 줄을 만든다. 조건(condition)은 cond_ 접두사를 붙여 펼친다 → cond_n_docs, cond_gold_pos ..."""
    return {
        "uid": inst.uid,
        "model": model,
        **{f"cond_{k}": v for k, v in inst.condition.items()},
        "question": inst.question,
        "answers": inst.answers,
        "output": output,
        "correct": correct,
        "usage": usage,
        "error": error,
    }


def append_record(f: IO[str], rec: dict[str, Any]) -> None:
    """한 줄 쓰고 바로 디스크에 반영 → 중간에 끊겨도 답한 만큼은 남는다."""
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()


def load_results(paths: list[Path]) -> pd.DataFrame:
    """결과 jsonl 파일들을 하나의 표로 읽는다. 에러 난 줄은 빼고, (모델, uid)마다 마지막 성공 결과만 남긴다.

    주요 열: model, uid, cond_n_docs, cond_gold_pos(0-indexed), cond_q_idx, cond_mode, correct(1.0/0.0)
    cond_mode: "closedbook" / "oracle", 위치 sweep 문항은 비어 있음(NaN).
    """
    df = pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)
    n_err = int(df["error"].notna().sum())
    # 실패한 호출이 먼저 기록되고, 재실행으로 성공한 결과가 나중에 덧붙는다 → 마지막 성공만 사용
    df = df[df["error"].isna()].drop_duplicates(["model", "uid"], keep="last")
    if n_err:
        print(f"note: {n_err} errored rows ignored (rerun the same command to retry them)")
    if "cond_mode" not in df:
        df["cond_mode"] = None
    return df


def load_all_results() -> pd.DataFrame:
    """results/litm/ 아래 모든 모델의 결과."""
    return load_results(sorted(RESULTS_DIR.glob("*.jsonl")))
