"""MuSiQue 실험 간 비교 그래프 (모델 호출 없음, 쌓인 결과만 읽음).

각 데이터셋 자체의 그래프(U자, 히트맵)는 run.py --analyze-only 가 그린다. 여기서는 데이터셋을 섞어서 비교한다:
  1. baselines        : closed-book / oracle(합친 1문서) / oracle(나눈 문서, hop 순·역순) × 2-hop, 3hop1, 3hop2
  2. packaging (표)   : 같은 자리, 다른 포장 — 합친 문서 1개 vs 바로 붙인 원본 두 문서 (맨 앞 / 가운데 / 맨 끝 / oracle).
                        그래프 없이 표로 출력한다 (doc/results.md 에 옮겨 적는다).
hop1·hop2 위치별 평균은 원본 2-hop 히트맵의 가장자리 띠로 그린다 (run.py --dataset musique2hop_split --analyze-only).

실행 (experiments/ 에서):  uv run python scripts/compare_plots.py [--models llama2-13b-chat] [--limit 1250]
"""

from __future__ import annotations

import argparse
import contextlib
import io

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # 화면 없이 파일로만 저장

from harness import load
from run import DATASETS, MODELS

from context_study.analysis import baseline_accuracy, packaging_test
from context_study.paths import RESULTS_DIR
from context_study.report import plot_baselines
from context_study.store import results_path

MUSIQUE_DATASETS = ["musique2hop", "musique2hop_split", "musique3hop", "musique3hop_split"]


def main() -> None:
    ap = argparse.ArgumentParser(description="MuSiQue 실험 간 비교 그래프")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=["llama2-13b-chat"])
    ap.add_argument("--limit", type=int, default=1250, help="run.py 에 준 --limit 과 같게")
    args = ap.parse_args()

    runs = []
    for m in args.models:
        runs.append(MODELS[m].resolve("", offline=True))  # 분석만: 서버에 묻지 않음

    # 데이터셋마다 harness.load 로 읽어야 컨텍스트 초과 질문이 그 데이터셋의 모든 조건에서 빠진다
    frames: dict[str, pd.DataFrame] = {}
    for name in MUSIQUE_DATASETS:
        with contextlib.redirect_stdout(io.StringIO()):  # build/load 의 안내 출력 숨김
            instances = DATASETS[name].build(args.limit)
            df, _done = load(runs, instances)
        frames[name] = df
        print(f"{name:20s} 결과 {len(df)}줄, 질문 {df['cond_q_idx'].nunique() if len(df) else 0}개")

    models_tag = "+".join(results_path(r.model).stem for r in runs)
    out_dir = RESULTS_DIR / "plots"

    all_baselines = pd.concat(list(frames.values()), ignore_index=True)
    # closed-book uid 는 합친·나눈 데이터셋이 공유하므로 두 번 들어온다 → 한 번만
    all_baselines = all_baselines.drop_duplicates(["model", "uid"])
    plot_baselines(baseline_accuracy(all_baselines), out_dir / f"baselines_musique_{models_tag}.png")

    # 같은 자리끼리: 합친 문서 위치 p (19문서) vs 원본 두 문서를 바로 붙인 배치 (20문서, 두 순서). 0-indexed
    matches = [
        ("start (1 / 1-2)", 0, [(0, 1), (1, 0)]),
        ("middle (10 / 10-11)", 9, [(9, 10), (10, 9)]),
        ("end (19 / 19-20)", 18, [(18, 19), (19, 18)]),
        ("oracle", -1, []),
    ]
    # packaging_test 는 모델 하나를 가정 (질문 번호로 짝지음) → 모델마다 따로 부른다
    for r in runs:
        merged = frames["musique2hop"]
        separate = frames["musique2hop_split"]
        merged_one = merged[merged["model"] == r.model]
        separate_one = separate[separate["model"] == r.model]
        packaging = packaging_test(merged_one, separate_one, matches)
        print(f"\n== 같은 자리, 다른 포장 [{r.model}] (합친 - 붙인, 질문끼리 짝지은 차이 [95% CI])")
        print(packaging.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
