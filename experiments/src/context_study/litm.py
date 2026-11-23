"""Lost in the Middle (Liu et al., 2023) 다중 문서 QA: 데이터 로드, 프롬프트, 채점.

데이터: github.com/nelson-liu/lost-in-the-middle 의 qa_data/ (data/raw/litm 에 clone).
프롬프트 문구와 채점 함수는 원 저장소 코드를 그대로 옮겼다. 바꾸면 논문 결과와 비교할 수 없게 된다.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import regex

# 경로: experiments/ (pyproject, .env 위치) 와 저장소 루트 (data/, results/ 위치)
EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]
ROOT = Path(os.getenv("CONTEXT_STUDY_ROOT") or EXPERIMENTS_DIR.parent)
QA_DIR = ROOT / "data" / "raw" / "litm" / "qa_data"
RESULTS_DIR = ROOT / "results" / "litm"

# 논문 그래프에 나온 정답 문서 위치 (0-indexed). 예: 20문서 → 1, 5, 10, 15, 20번째
PAPER_GOLD_POSITIONS = {10: [0, 4, 9], 20: [0, 4, 9, 14, 19], 30: [0, 4, 9, 14, 19, 24, 29]}

# 원 저장소 프롬프트 그대로 (문서가 있을 때 / 없을 때)
QA_PROMPT = (
    "Write a high-quality answer for the given question using only the provided search results "
    "(some of which might be irrelevant).\n\n{search_results}\n\nQuestion: {question}\nAnswer:"
)
CLOSEDBOOK_PROMPT = "Question: {question}\nAnswer:"


@dataclass(frozen=True)
class Instance:
    """모델에 보낼 문항 하나.

    uid       : 결과 파일에서 이 문항을 식별하는 키. 이미 답한 uid는 재실행 때 건너뛴다 (resume 캐시).
                형식: litm/n{문서수}_g{정답위치}/{질문번호}, litm/closedbook/{질문번호}, litm/oracle/{질문번호}
    question  : 질문
    answers   : 정답 후보 목록 (하나라도 답변에 들어 있으면 정답)
    docs      : 프롬프트에 들어갈 문서들. 원본 ctxs 그대로 {title, text, isgold, hasanswer, ...}
    condition : 실험 조건 (n_docs, gold_pos, q_idx, mode). 결과 파일에 cond_* 열로 저장되어 분석에 쓰인다.
    """

    uid: str
    question: str
    answers: list[str]
    docs: list[dict[str, Any]]
    condition: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt(self) -> str:
        """문서가 없으면 closed-book 프롬프트, 있으면 'Document [k](Title: ...) 본문' 목록을 넣은 프롬프트."""
        if not self.docs:
            return CLOSEDBOOK_PROMPT.format(question=self.question)
        # 프롬프트 속 문서 번호는 1부터 (논문과 동일). 코드의 gold_pos는 0부터.
        docs = "\n".join(f"Document [{i + 1}](Title: {d['title']}) {d['text']}" for i, d in enumerate(self.docs))
        return QA_PROMPT.format(question=self.question, search_results=docs)


def load_with_gold_at(n_docs: int, gold_pos: int, limit: int | None = None, seed: int = 0) -> list[Instance]:
    """문서 n_docs개 중 정답 문서를 gold_pos(0-indexed) 위치에 둔 문항 목록을 만든다.

    - gold_pos는 0..n_docs-1 아무 위치나 가능 (논문이 공개하지 않은 위치도 만들 수 있음).
    - 같은 seed면 어느 위치·문서 수에서든 같은 질문이 뽑힌다 → 위치끼리 공정하게 비교 가능.

    논문의 gold_at_K 파일들은 방해 문서(정답 없는 문서)의 내용과 순서가 모두 같고, 정답 문서가 놓인
    자리만 다르다. 그래서 gold_at_0 파일 하나에서 정답 문서를 원하는 위치로 옮겨 모든 위치를 만든다.
    (논문이 공개한 위치에 대해서는 원본 파일과 완전히 같음을 확인했다.)
    """
    if not 0 <= gold_pos < n_docs:
        raise ValueError(f"gold_pos must be in [0, {n_docs - 1}], got {gold_pos}")
    path = QA_DIR / f"{n_docs}_total_documents" / f"nq-open-{n_docs}_total_documents_gold_at_0.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    # limit가 있으면 seed로 고정된 무작위 표본, 없으면 전체 (2655문항)
    idx = range(len(rows))
    if limit is not None and limit < len(rows):
        idx = sorted(random.Random(seed).sample(idx, limit))

    out = []
    for i in idx:
        gold, *distractors = rows[i]["ctxs"]  # gold_at_0 파일이므로 첫 문서가 정답 문서
        assert gold["isgold"], f"q{i}: gold not at position 0"
        out.append(
            Instance(
                uid=f"litm/n{n_docs}_g{gold_pos}/{i}",
                question=rows[i]["question"],
                answers=rows[i]["answers"],
                # 방해 문서 사이 gold_pos 자리에 정답 문서를 끼워 넣는다
                docs=distractors[:gold_pos] + [gold] + distractors[gold_pos:],
                condition={"n_docs": n_docs, "gold_pos": gold_pos, "q_idx": i},
            )
        )
    return out


def normalize_answer(s: str) -> str:
    """소문자화, 구두점 제거, 관사(a/an/the) 제거, 공백 정리. (원 저장소 그대로)"""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = regex.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def best_subspan_em(prediction: str, ground_truths: list[str]) -> float:
    """정답 후보 중 하나라도 (정규화 후) 모델 답변 안에 포함되면 1.0, 아니면 0.0. 논문의 채점 방식.

    답변이 길어도 정답 문자열만 들어 있으면 맞은 것으로 본다.
    """
    pred = normalize_answer(prediction)
    return float(any(normalize_answer(gt) in pred for gt in ground_truths))
