"""data/musique/musique_1answer.jsonl 에서 2-hop 문항만 골라 data/musique/musique_2hop.jsonl 로 저장한다.

musique_1answer.jsonl = MuSiQue answerable dev(2417문항)에서 hop마다 있던 supporting 문단들을
문단 하나("[Source k: 제목]\\n본문" 블록들)로 합친 파일. 2-hop은 id가 "2hop__" 로 시작한다.
원본 순서·내용을 그대로 두고 줄만 고르므로 여러 번 돌려도 결과가 같다.

실행 (experiments/ 에서):  uv run python scripts/make_musique_2hop.py
"""

from __future__ import annotations

import json

from context_study.paths import MUSIQUE_2HOP_PATH, MUSIQUE_DIR

SRC = MUSIQUE_DIR / "musique_1answer.jsonl"


def main() -> None:
    kept_lines: list[str] = []
    total = 0
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            total += 1
            row = json.loads(line)
            if not row["id"].startswith("2hop__"):
                continue
            supporting = [p for p in row["paragraphs"] if p["is_supporting"]]
            assert len(supporting) == 1, f"{row['id']}: 합쳐진 정답 문단이 1개가 아님"
            kept_lines.append(line if line.endswith("\n") else line + "\n")

    MUSIQUE_2HOP_PATH.write_text("".join(kept_lines), encoding="utf-8")
    print(f"{SRC.name} {total}문항 중 2-hop {len(kept_lines)}문항 -> {MUSIQUE_2HOP_PATH}")


if __name__ == "__main__":
    main()
