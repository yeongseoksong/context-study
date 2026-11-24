"""[데이터 계층] 원본 데이터를 읽어 문항(Instance)을 만든다. 모델·결과 파일과는 무관.

데이터: github.com/nelson-liu/lost-in-the-middle 의 qa_data/ (data/raw/litm 에 clone).
"""

from __future__ import annotations

import gzip
import json
import random
import re
import subprocess
from dataclasses import dataclass, field
from typing import Any

from .paths import MUSIQUE_HOP_PATHS, QA_DIR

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


# ── MuSiQue 2-hop ────────────────────────────────────────────────────
# musique_2hop.jsonl 의 정답 문단은 hop마다 있던 문단 2개를 이 형식으로 합친 것:
#   title = "제목1 | 제목2",  text = "[Source 1: 제목1]\n본문1\n\n[Source 2: 제목2]\n본문2"
MUSIQUE_SOURCE_HEADER = re.compile(r"\[Source (\d+): (.*?)\]\n")


def musique_n_docs(hops: int, split: bool) -> int:
    """MuSiQue 한 문항의 문서 수. 원본은 문단 20개 → 정답 hop 문단을 합치면 20 - hops + 1, 나누면 20."""
    if split:
        return 20
    return 20 - hops + 1


def _pick_musique(hops: int, limit: int | None, seed: int) -> list[tuple[int, dict[str, Any]]]:
    """hops-hop 파일에서 원본 문단이 20개였던 문항만 골라 (줄 번호, 행) 목록으로. limit가 있으면 seed로 고정된 표본.

    줄 번호가 q_idx 이므로, 합친 버전과 나눈 버전이 같은 seed면 같은 질문이 뽑힌다.
    원본부터 문단이 적은 문항(2-hop 2개, 3-hop 14개)은 위치 비교가 안 되므로 뺀다.
    """
    want = musique_n_docs(hops, split=False)
    eligible: list[tuple[int, dict[str, Any]]] = []
    with MUSIQUE_HOP_PATHS[hops].open(encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            row = json.loads(line)
            if len(row["paragraphs"]) == want:
                eligible.append((line_no, row))

    if limit is None or limit >= len(eligible):
        return eligible
    picked_positions = sorted(random.Random(seed).sample(range(len(eligible)), limit))  # load_with_gold_at 과 같은 방식
    picked = []
    for k in picked_positions:
        picked.append(eligible[k])
    return picked


def _musique_condition(hops: int, row: dict[str, Any], condition: dict[str, Any]) -> dict[str, Any]:
    """3-hop 이상이면 문항 구조(hop_type: 3hop1=체인, 3hop2=합류)를 조건에 붙인다. 2-hop 은 기존 기록과 같게 그대로."""
    if hops >= 3:
        condition["hop_type"] = row["id"].split("__")[0]
    return condition


def _musique_gold_and_distractors(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(합친 정답 문단, 방해 문단 목록[원본 순서]). 문서 형식은 build_prompt 가 읽는 {title, text, isgold}."""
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
    return gold, distractors


def split_merged_gold(gold: dict[str, Any]) -> list[dict[str, Any]]:
    """합친 정답 문단을 hop 순서대로 원래 문단들로 되돌린다. → [{title, text, isgold, hop(1부터)}, ...]

    원본 MuSiQue 의 supporting 문단과 글자까지 같다는 것을 확인했다 (2-hop 1250문항).
    """
    headers = list(MUSIQUE_SOURCE_HEADER.finditer(gold["text"]))
    assert headers and headers[0].start() == 0, f"[Source k: ...] 형식이 아님: {gold['title']}"
    docs = []
    for k, h in enumerate(headers):
        end = len(gold["text"])
        if k + 1 < len(headers):
            end = headers[k + 1].start() - 2  # 다음 블록 앞의 "\n\n" 제외
        assert int(h.group(1)) == k + 1
        docs.append({"title": h.group(2), "text": gold["text"][h.end():end], "isgold": True, "hop": k + 1})
    return docs


def load_musique_merged_at(hops: int, gold_pos: int, limit: int | None = None, seed: int = 0) -> list[Instance]:
    """MuSiQue hops-hop 에서 합친 정답 문단을 gold_pos(0-indexed)에 둔 문항 목록 (문서 20 - hops + 1개).

    load_with_gold_at 과 같은 규칙: 정답 문단을 빼고 방해 문단은 원본 순서 그대로, gold_pos 자리에 끼워 넣는다.
    같은 seed면 어느 위치에서든 같은 질문. q_idx 는 musique_{hops}hop.jsonl 의 줄 번호(0부터).
    uid: musique{hops}hop/n{문서 수}_g{gold_pos}/{q_idx}
    """
    n_docs = musique_n_docs(hops, split=False)
    if not 0 <= gold_pos < n_docs:
        raise ValueError(f"gold_pos must be in [0, {n_docs - 1}], got {gold_pos}")
    out = []
    for line_no, row in _pick_musique(hops, limit, seed):
        gold, distractors = _musique_gold_and_distractors(row)
        condition = {"n_docs": n_docs, "gold_pos": gold_pos, "q_idx": line_no}
        out.append(
            Instance(
                uid=f"musique{hops}hop/n{n_docs}_g{gold_pos}/{line_no}",
                question=row["question"],
                answers=[row["answer"]] + row["answer_aliases"],
                docs=distractors[:gold_pos] + [gold] + distractors[gold_pos:],
                condition=_musique_condition(hops, row, condition),
            )
        )
    return out


# 정답 문서 k번째 위치의 condition 키 (hop1 → gold_pos, hop2 → gold_pos2, hop3 → gold_pos3)
GOLD_POS_KEYS = ("gold_pos", "gold_pos2", "gold_pos3")


def load_musique_split_at(hops: int, positions: tuple[int, ...], limit: int | None = None, seed: int = 0) -> list[Instance]:
    """MuSiQue hops-hop 의 정답 문단을 hop 별로 나눠, hop k 문단을 positions[k-1] (0-indexed)에 놓는다.

    문서 20개 (정답 hops개 + 방해). 합친 버전과 텍스트가 같고 배치만 다르다.
    방해 문단은 원본 순서 그대로 남은 자리를 채운다. 같은 seed면 합친 버전과 같은 질문(q_idx)이 뽑힌다.
    condition: gold_pos = hop1 위치, gold_pos2 = hop2 위치, (3-hop) gold_pos3 = hop3 위치.
    uid: musique{hops}hop_split/n20_g{hop1}_{hop2}[_{hop3}]/{q_idx}
    """
    n_docs = musique_n_docs(hops, split=True)
    if len(positions) != hops or len(set(positions)) != hops:
        raise ValueError(f"need {hops} different positions, got {positions}")
    for pos in positions:
        if not 0 <= pos < n_docs:
            raise ValueError(f"positions must be in [0, {n_docs - 1}], got {positions}")

    slot_to_hop: dict[int, int] = {}
    for k, pos in enumerate(positions):
        slot_to_hop[pos] = k
    pos_label = "_".join(str(pos) for pos in positions)

    out = []
    for line_no, row in _pick_musique(hops, limit, seed):
        gold, distractors = _musique_gold_and_distractors(row)
        hop_docs = split_merged_gold(gold)
        assert len(hop_docs) == hops, f"{row['id']}: {hops}-hop 인데 문단이 {len(hop_docs)}개"

        docs = []
        remaining = list(distractors)
        for slot in range(n_docs):
            if slot in slot_to_hop:
                docs.append(hop_docs[slot_to_hop[slot]])
            else:
                docs.append(remaining.pop(0))
        assert not remaining

        condition: dict[str, Any] = {"n_docs": n_docs}
        for k, pos in enumerate(positions):
            condition[GOLD_POS_KEYS[k]] = pos
        condition["q_idx"] = line_no
        out.append(
            Instance(
                uid=f"musique{hops}hop_split/n{n_docs}_g{pos_label}/{line_no}",
                question=row["question"],
                answers=[row["answer"]] + row["answer_aliases"],
                docs=docs,
                condition=_musique_condition(hops, row, condition),
            )
        )
    return out
