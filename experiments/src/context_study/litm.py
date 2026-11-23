"""Lost in the Middle (Liu et al., 2023) multi-document QA: data, prompt, metric.

Data: github.com/nelson-liu/lost-in-the-middle qa_data/ (cloned into data/raw/litm).
Prompt and metric are copied verbatim from that repo.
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

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]  # experiments/: pyproject, .env
ROOT = Path(os.getenv("CONTEXT_STUDY_ROOT") or EXPERIMENTS_DIR.parent)  # repo root: data/, results/
QA_DIR = ROOT / "data" / "raw" / "litm" / "qa_data"
RESULTS_DIR = ROOT / "results" / "litm"

PAPER_GOLD_POSITIONS = {10: [0, 4, 9], 20: [0, 4, 9, 14, 19], 30: [0, 4, 9, 14, 19, 24, 29]}

QA_PROMPT = (
    "Write a high-quality answer for the given question using only the provided search results "
    "(some of which might be irrelevant).\n\n{search_results}\n\nQuestion: {question}\nAnswer:"
)
CLOSEDBOOK_PROMPT = "Question: {question}\nAnswer:"


@dataclass(frozen=True)
class Instance:
    uid: str
    question: str
    answers: list[str]
    docs: list[dict[str, Any]]  # raw ctxs: {title, text, isgold, hasanswer, ...}
    condition: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt(self) -> str:
        if not self.docs:
            return CLOSEDBOOK_PROMPT.format(question=self.question)
        docs = "\n".join(f"Document [{i + 1}](Title: {d['title']}) {d['text']}" for i, d in enumerate(self.docs))
        return QA_PROMPT.format(question=self.question, search_results=docs)


def load_with_gold_at(n_docs: int, gold_pos: int, limit: int | None = None, seed: int = 0) -> list[Instance]:
    """One (n_docs, gold_pos) cell; gold_pos can be any 0..n_docs-1. Same seed -> same questions everywhere.

    The paper's gold_at_K files share identical distractors in identical order and differ only in
    where the gold doc sits, so every position is built from gold_at_0 by moving the gold doc.
    """
    if not 0 <= gold_pos < n_docs:
        raise ValueError(f"gold_pos must be in [0, {n_docs - 1}], got {gold_pos}")
    path = QA_DIR / f"{n_docs}_total_documents" / f"nq-open-{n_docs}_total_documents_gold_at_0.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    idx = range(len(rows))
    if limit is not None and limit < len(rows):
        idx = sorted(random.Random(seed).sample(idx, limit))
    out = []
    for i in idx:
        gold, *distractors = rows[i]["ctxs"]
        assert gold["isgold"], f"q{i}: gold not at position 0"
        out.append(
            Instance(
                uid=f"litm/n{n_docs}_g{gold_pos}/{i}",
                question=rows[i]["question"],
                answers=rows[i]["answers"],
                docs=distractors[:gold_pos] + [gold] + distractors[gold_pos:],
                condition={"n_docs": n_docs, "gold_pos": gold_pos, "q_idx": i},
            )
        )
    return out


def normalize_answer(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = regex.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def best_subspan_em(prediction: str, ground_truths: list[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(normalize_answer(gt) in pred for gt in ground_truths))
