"""data/musique/musique_1answer.jsonl 을 hop 수별 파일로 나눈다.

    musique_2hop.jsonl : id 가 "2hop__" 인 문항 (1252)
    musique_3hop.jsonl : id 가 "3hop1__"(체인 A→B→C) 또는 "3hop2__"(합류 (A,B)→C) 인 문항 (760)

musique_1answer.jsonl = MuSiQue answerable dev(2417문항)에서 hop마다 있던 supporting 문단들을
문단 하나("[Source k: 제목]\\n본문" 블록들)로 합친 파일. 원본 순서·내용을 그대로 두고 줄만 고르므로
여러 번 돌려도 결과가 같다 (줄 번호 = 실험의 q_idx 라서 바뀌면 안 된다).

실행 (experiments/ 에서):  uv run python scripts/make_musique_hops.py
"""

from __future__ import annotations

import json

from context_study.paths import MUSIQUE_DIR, MUSIQUE_HOP_PATHS

SRC = MUSIQUE_DIR / "musique_1answer.jsonl"


def hop_count(question_id: str) -> int:
    """MuSiQue id 앞부분의 hop 수. 예: "3hop2__123_456" → 3"""
    return int(question_id[0])


def main() -> None:
    lines_by_hops: dict[int, list[str]] = {}
    for hops in MUSIQUE_HOP_PATHS:
        lines_by_hops[hops] = []

    with SRC.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            hops = hop_count(row["id"])
            if hops not in lines_by_hops:
                continue
            supporting = [p for p in row["paragraphs"] if p["is_supporting"]]
            assert len(supporting) == 1, f"{row['id']}: 합쳐진 정답 문단이 1개가 아님"
            lines_by_hops[hops].append(line if line.endswith("\n") else line + "\n")

    for hops, path in MUSIQUE_HOP_PATHS.items():
        path.write_text("".join(lines_by_hops[hops]), encoding="utf-8")
        print(f"{hops}-hop {len(lines_by_hops[hops])}문항 -> {path}")


if __name__ == "__main__":
    main()
