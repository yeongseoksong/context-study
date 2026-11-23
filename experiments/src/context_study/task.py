"""[데이터 계층] 과제 정의: 프롬프트와 채점. 논문 원 저장소 코드를 그대로 옮긴 부분만 모았다.

여기를 바꾸면 논문 결과, 그리고 이미 쌓인 results/ 와 비교할 수 없게 된다.
"""

from __future__ import annotations

import string

import regex

from .data import Instance

# 원 저장소 프롬프트 그대로 (문서가 있을 때 / 없을 때)
QA_PROMPT = (
    "Write a high-quality answer for the given question using only the provided search results "
    "(some of which might be irrelevant).\n\n{search_results}\n\nQuestion: {question}\nAnswer:"
)
CLOSEDBOOK_PROMPT = "Question: {question}\nAnswer:"


def build_prompt(inst: Instance) -> str:
    """문서가 없으면 closed-book 프롬프트, 있으면 'Document [k](Title: ...) 본문' 목록을 넣은 프롬프트."""
    if not inst.docs:
        return CLOSEDBOOK_PROMPT.format(question=inst.question)
    # 프롬프트 속 문서 번호는 1부터 (논문과 동일). 코드의 gold_pos는 0부터.
    docs = "\n".join(f"Document [{i + 1}](Title: {d['title']}) {d['text']}" for i, d in enumerate(inst.docs))
    return QA_PROMPT.format(question=inst.question, search_results=docs)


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
