"""[데이터 계층] 원본 데이터를 읽어 문항(Instance)을 만든다. 모델·결과 파일과는 무관.

데이터: github.com/nelson-liu/lost-in-the-middle 의 qa_data/ (data/raw/litm 에 clone).
"""

from __future__ import annotations

import gzip
import json
import random
import subprocess
from dataclasses import dataclass, field
from typing import Any

from .paths import MUSIQUE_2HOP_PATH, QA_DIR

DATA_REPO = "https://github.com/nelson-liu/lost-in-the-middle.git"
LITM_DIR = QA_DIR.parent  # data/raw/litm (논문 저장소 sparse clone)

# 논문 그래프에 나온 정답 문서 위치 (0-indexed). 예: 20문서 → 1, 5, 10, 15, 20번째
PAPER_GOLD_POSITIONS = {10: [0, 4, 9], 20: [0, 4, 9, 14, 19], 30: [0, 4, 9, 14, 19, 24, 29]}


@dataclass(frozen=True)
class Instance:
    """모델에 보낼 문항 하나 (데이터만 담는다. 프롬프트 문자열은 task.build_prompt 가 만든다).

    uid       : 결과 파일에서 이 문항을 식별하는 키. 이미 답한 uid는 재실행 때 건너뛴다 (resume 캐시).
                형식: litm/n{문서수}_g{정답위치}/{질문번호}, litm/closedbook/{질문번호}, litm/oracle/{질문번호}
    question  : 질문
    answers   : 정답 후보 목록 (하나라도 답변에 들어 있으면 정답)
    docs      : 프롬프트에 들어갈 문서들. 원본 ctxs 그대로 {title, text, isgold, hasanswer, ...}. 비면 closed-book
    condition : 실험 조건 (n_docs, gold_pos, q_idx, mode). 결과 파일에 cond_* 열로 저장되어 분석에 쓰인다.
    """

    uid: str
    question: str
    answers: list[str]
    docs: list[dict[str, Any]]
    condition: dict[str, Any] = field(default_factory=dict)


def ensure_qa_data() -> None:
    """data/raw/litm 이 없으면 논문 저장소에서 qa_data/ 만 받아온다 (git sparse clone, 약 245MB, 한 번만).

    data/ 는 gitignore 라 git clone 으로는 안 따라온다. 새 PC·서버에서 처음 돌릴 때 자동으로 채워진다.
    """
    if QA_DIR.exists():
        return
    if LITM_DIR.exists() and any(LITM_DIR.iterdir()):
        raise FileNotFoundError(f"{LITM_DIR} 는 있는데 qa_data/ 가 없음 → 지우고 다시 실행하거나 README의 데이터 받기 참고")
    print(f"데이터 없음 → {DATA_REPO} 에서 qa_data/ 받는 중 ({LITM_DIR}, 약 245MB, 처음 한 번만)")
    LITM_DIR.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", DATA_REPO, str(LITM_DIR)], check=True)
    subprocess.run(["git", "-C", str(LITM_DIR), "sparse-checkout", "set", "qa_data", "src/lost_in_the_middle/prompts"], check=True)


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
    ensure_qa_data()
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


def load_musique_with_gold_at(n_docs: int, gold_pos: int, limit: int | None = None, seed: int = 0) -> list[Instance]:
    """MuSiQue 2-hop(data/musique/musique_2hop.jsonl)에서 합친 정답 문단을 gold_pos(0-indexed)에 둔 문항 목록.

    load_with_gold_at 과 같은 규칙:
    - 정답 문단 하나를 빼고, 나머지 방해 문단은 원본 순서 그대로 둔 채 gold_pos 자리에 끼워 넣는다.
    - 같은 seed면 어느 위치에서든 같은 질문이 뽑힌다.
    문서 수가 n_docs가 아닌 문항(원본부터 문단이 적은 것)은 위치 비교가 안 되므로 뺀다.
    q_idx 는 musique_2hop.jsonl 의 줄 번호(0부터).
    """
    if not 0 <= gold_pos < n_docs:
        raise ValueError(f"gold_pos must be in [0, {n_docs - 1}], got {gold_pos}")

    # (줄 번호, 행) 중 문서 수가 n_docs 인 것만
    eligible: list[tuple[int, dict[str, Any]]] = []
    with MUSIQUE_2HOP_PATH.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            row = json.loads(line)
            if len(row["paragraphs"]) == n_docs:
                eligible.append((line_no, row))

    # limit가 있으면 seed로 고정된 무작위 표본 (load_with_gold_at 과 같은 방식)
    picked = eligible
    if limit is not None and limit < len(eligible):
        picked_positions = sorted(random.Random(seed).sample(range(len(eligible)), limit))
        picked = []
        for k in picked_positions:
            picked.append(eligible[k])

    out = []
    for line_no, row in picked:
        gold = None
        distractors = []
        for p in row["paragraphs"]:
            doc = {"title": p["title"], "text": p["paragraph_text"], "isgold": p["is_supporting"]}
            if p["is_supporting"]:
                assert gold is None, f"{row['id']}: 정답 문단이 2개 이상"
                gold = doc
            else:
                distractors.append(doc)
        assert gold is not None, f"{row['id']}: 정답 문단 없음"

        answers = [row["answer"]] + row["answer_aliases"]
        out.append(
            Instance(
                uid=f"musique2hop/n{n_docs}_g{gold_pos}/{line_no}",
                question=row["question"],
                answers=answers,
                docs=distractors[:gold_pos] + [gold] + distractors[gold_pos:],
                condition={"n_docs": n_docs, "gold_pos": gold_pos, "q_idx": line_no},
            )
        )
    return out
