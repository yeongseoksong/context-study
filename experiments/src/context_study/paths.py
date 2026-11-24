"""경로 설정. 모든 계층이 여기서 경로를 가져간다 (다른 모듈을 import 하지 않는 최하위 모듈)."""

from __future__ import annotations

import os
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]  # experiments/: pyproject, .env
ROOT = Path(os.getenv("CONTEXT_STUDY_ROOT") or EXPERIMENTS_DIR.parent)  # 저장소 루트: data/, results/

QA_DIR = ROOT / "data" / "raw" / "litm" / "qa_data"  # 원본 데이터 (논문 저장소 qa_data/)
MUSIQUE_DIR = ROOT / "data" / "musique"  # MuSiQue (정답 문단을 하나로 합친 버전, 커밋됨)
# scripts/make_musique_hops.py 가 만든 hop 수별 부분집합 (hop 수 → 파일). 줄 번호 = q_idx
MUSIQUE_HOP_PATHS = {
    2: MUSIQUE_DIR / "musique_2hop.jsonl",
    3: MUSIQUE_DIR / "musique_3hop.jsonl",  # 3hop1(체인) + 3hop2(합류)
}
RESULTS_DIR = ROOT / "results" / "litm"  # 모델별 원본 결과 jsonl
SUMMARY_PATH = ROOT / "results" / "summary" / "litm.json"  # 리뷰 웹페이지가 읽는 요약
