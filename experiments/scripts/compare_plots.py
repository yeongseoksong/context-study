"""MuSiQue 실험 간 비교 그래프 (모델 호출 없음, 쌓인 결과만 읽음).

각 데이터셋 자체의 그래프(U자, 히트맵)는 run.py --analyze-only 가 그린다. 여기서는 데이터셋을 섞어서 비교한다:
  1. baselines        : closed-book / oracle(합친 1문서) / oracle(나눈 문서, hop 순·역순) × 2-hop, 3hop1, 3hop2
  2. hop_position     : hop1(다리)·hop2(답이 든 문서) 위치를 따로 바꿀 때의 정확도 + 합친 문단의 U자
  3. weakest_link     : 정답 2개 배치마다 '가장 안 보이는 근거' vs 실제 정확도, 색 = 근거 간 거리

실행 (experiments/ 에서):  uv run python scripts/compare_plots.py [--models llama2-13b-chat] [--limit 1250]
"""

from __future__ import annotations

import argparse
import contextlib
import io

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # 화면 없이 파일로만 저장

from harness import GRID, load
from run import DATASETS, MODELS

from context_study.analysis import (
    accuracy_by_position,
    baseline_accuracy,
    hop_position_effect,
    pair_accuracy,
    weakest_link_table,
)
from context_study.paths import RESULTS_DIR
from context_study.report import plot_baselines, plot_hop_position_effect, plot_weakest_link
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

    single_curve = accuracy_by_position(frames["musique2hop"])
    pairs = pair_accuracy(frames["musique2hop_split"])
    plot_hop_position_effect(hop_position_effect(pairs, GRID), single_curve,
                             out_dir / f"hop_position_musique2hop_{models_tag}.png")
    plot_weakest_link(weakest_link_table(pairs, single_curve), out_dir / f"weakest_link_musique2hop_{models_tag}.png")


if __name__ == "__main__":
    main()
