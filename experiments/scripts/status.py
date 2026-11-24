"""실험 진행 현황: 데이터셋 × 결과 파일(모델)마다 완료한 uid 수. README 의 실험 표 체크에 쓴다.

컨텍스트 초과로 서버가 거절한 uid 는 '초과'로 따로 센다 (다시 보내도 거절되므로 끝난 것으로 본다).

실행 (experiments/ 에서):
  uv run python scripts/status.py                          # 등록된 모든 데이터셋, limit 1250
  uv run python scripts/status.py --dataset 20docs --limit 1000
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

from harness import OVERFLOW
from run import DATASETS

from context_study.paths import RESULTS_DIR
from context_study.store import completed_uids, failed_uids


def overflow_in_file(path: Path, want: set[str]) -> set[str]:
    """결과 파일에서 컨텍스트 초과로만 실패한(성공 기록이 없는) uid."""
    out = set()
    for uid, error in failed_uids(path).items():
        if uid in want and any(k in error for k in OVERFLOW):
            out.add(uid)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="실험 진행 현황")
    ap.add_argument("--dataset", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=1250, help="run.py 에 준 --limit 과 같게 (값이 다르면 질문 집합이 달라짐)")
    args = ap.parse_args()

    files = sorted(RESULTS_DIR.glob("*.jsonl"))
    print(f"{'dataset':20s} {'결과 파일':52s} {'완료':>7s} {'초과':>6s} {'전체':>7s}  상태")
    for name in args.dataset:
        with contextlib.redirect_stdout(io.StringIO()):  # build() 의 안내 출력 숨김
            want = {i.uid for i in DATASETS[name].build(args.limit)}
        for path in files:
            done = want & completed_uids(path)
            if not done:
                continue  # 이 모델로는 아직 안 돌린 데이터셋
            over = overflow_in_file(path, want)
            state = "완료" if len(done) + len(over) >= len(want) else "진행 중"
            print(f"{name:20s} {path.name:52s} {len(done):7d} {len(over):6d} {len(want):7d}  {state}")


if __name__ == "__main__":
    main()
