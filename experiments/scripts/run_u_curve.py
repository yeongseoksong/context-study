"""U자 곡선 실험 (jupyter/02_u_curve_current_models.ipynb 와 같은 내용의 스크립트 버전).

질문: 정답 문서가 처음/끝에 있을 때 정확도가 높고 가운데에서 떨어지는 U자 곡선이
      최근 오픈 모델(llama3.1:8b, qwen3:8b, gemma2:9b)에서도 나타나는가?
설계: 모델별로 closed-book 100 + oracle 100 + 20문서 × 정답 위치 1~20 × 100문항 = 2200문항 (같은 질문 집합).

실행 (experiments/ 에서):
  # 내 PC (터널 ../scripts/tunnel.sh 필요)
  uv run python scripts/run_u_curve.py
  # 연구실 서버에서 직접 (터널 불필요, tmux 안에서)
  uv run python scripts/run_u_curve.py --api http://localhost:22222
  # 실험 없이 쌓인 결과로 분석만 다시
  uv run python scripts/run_u_curve.py --analyze-only

결과: results/litm/<model>.jsonl (노트북과 같은 파일·같은 uid → 서로 이어서 실행 가능),
      results/litm/u_curve_20docs.png, results/summary/litm.json
설정을 바꾸면 노트북 02도 같이 바꿀 것 (두 곳이 같은 실험을 정의).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그래프를 파일로만 저장

import pandas as pd
from dotenv import load_dotenv

from context_study.analysis import accuracy_by_position, accuracy_table, u_shape_test
from context_study.data import Instance, load_with_gold_at
from context_study.llm import check_setup
from context_study.paths import EXPERIMENTS_DIR, RESULTS_DIR
from context_study.report import export_summary, plot_u_curve
from context_study.runner import run_batch
from context_study.store import load_results, results_path

# ── 실험 설정 (노트북 02 첫 셀과 동일) ─────────────────────────────
# 모델 → 서버 경로. GPU 1장당 Ollama 1개, Caddy가 /g5 /g6 /g7로 분배 (server/)
MODEL_ROUTES = {
    "llama3.1:8b": "/g5",
    "qwen3:8b": "/g6",
    "gemma2:9b": "/g7",
}
N_DOCS = 20
POSITIONS = list(range(N_DOCS))  # 0-indexed, 전체 20위치
SEED = 0  # 모든 조건·모델이 같은 질문 집합


def kw_for(model: str, api_base: str) -> dict:
    kw = {"api_base": api_base, "num_ctx": 8192}  # num_ctx: 안 늘리면 긴 프롬프트가 조용히 잘림
    if model.startswith("qwen3"):
        kw["think"] = False  # 안 끄면 100토큰을 전부 thinking에 써서 빈 답
    return kw


def build_instances(limit: int) -> list[Instance]:
    """closed-book + oracle + 위치 sweep. uid 형식은 노트북과 같아야 결과가 공유된다."""
    base = load_with_gold_at(N_DOCS, 0, limit=limit, seed=SEED)  # docs[0]이 정답 문서
    closedbook = [
        replace(i, uid=f"litm/closedbook/{i.condition['q_idx']}", docs=[],
                condition={**i.condition, "n_docs": 0, "gold_pos": -1, "mode": "closedbook"})
        for i in base
    ]
    oracle = [
        replace(i, uid=f"litm/oracle/{i.condition['q_idx']}", docs=i.docs[:1],
                condition={**i.condition, "n_docs": 1, "gold_pos": 0, "mode": "oracle"})
        for i in base
    ]
    sweep = [inst for pos in POSITIONS for inst in load_with_gold_at(N_DOCS, pos, limit=limit, seed=SEED)]
    instances = closedbook + oracle + sweep
    assert len({i.uid for i in instances}) == len(instances)
    print(f"closed-book {len(closedbook)} + oracle {len(oracle)} + sweep {len(sweep)} = {len(instances)} / 모델")
    return instances


def analyze(runs: list[tuple[str, dict]], instances: list[Instance]) -> bool:
    """결과 표·그래프·U자 판정·요약 JSON. 모든 문항이 끝났으면 True."""
    paths = [results_path(m) for m, _ in runs if results_path(m).exists()]
    if not paths:
        print("결과 파일 없음")
        return False
    want = {i.uid for i in instances}
    df = load_results(paths)
    df = df[df["uid"].isin(want)]  # 이 실험의 문항만

    complete = True
    print("\n== 완료 점검")
    for m, _ in runs:
        got = len(set(df.loc[df["model"] == m, "uid"]))
        complete &= got == len(want)
        print(f"  {m}: {got}/{len(want)}" + ("" if got == len(want) else "  ← 미완료: 다시 실행하면 남은 것만 이어서"))

    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", 100):
        print("\n== 조건별 정확도")
        print(accuracy_table(df).round(3))

    plot_u_curve(df, accuracy_by_position(df), RESULTS_DIR / "u_curve_20docs.png")

    if not complete:
        print("\n(미완료라 U자 판정은 건너뜀: 위치마다 같은 질문이 다 채워져야 공정한 비교)")
        return False

    print("\n== U자 판정  (primacy = 처음 - 가운데, recency = 끝 - 가운데, [95% CI], 두 하한 > 0 이면 U자)")
    for r in u_shape_test(df, N_DOCS).itertuples():
        verdict = "U자 재현" if r.u_shape else ("primacy만" if r.primacy_lo > 0 else "recency만" if r.recency_lo > 0 else "U자 아님")
        print(f"  {r.model:28s} 처음 {r.acc_first:.2f} | 가운데({r.middle}) {r.acc_middle:.2f} | 끝 {r.acc_last:.2f}"
              f"  → primacy {r.primacy:+.2f} [{r.primacy_lo:+.2f}, {r.primacy_hi:+.2f}],"
              f" recency {r.recency:+.2f} [{r.recency_lo:+.2f}, {r.recency_hi:+.2f}]  ⇒ {verdict}")
    export_summary()
    return True


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--api", default=os.getenv("LAB_API", "http://localhost:11435"),
                    help="Caddy 주소. 내 PC(터널): http://localhost:11435 (기본), 서버에서 직접: http://localhost:22222")
    ap.add_argument("--limit", type=int, default=100, help="조건당 문항 수 (기본 100, 전체 2655)")
    ap.add_argument("--concurrency", type=int, default=4, help="모델당 동시 요청 = 서버 OLLAMA_NUM_PARALLEL (기본 4)")
    ap.add_argument("--analyze-only", action="store_true", help="모델 호출 없이 쌓인 결과로 분석만")
    args = ap.parse_args()

    load_dotenv(EXPERIMENTS_DIR / ".env")
    runs = [(f"ollama_chat/{m}", kw_for(m, args.api + route)) for m, route in MODEL_ROUTES.items()]
    instances = build_instances(args.limit)

    if not args.analyze_only:
        print(f"\n== 서버 점검 ({args.api})")
        await asyncio.gather(*(check_setup(m, **kw) for m, kw in runs))
        print("\n== 실행 (세 모델 동시, 중단해도 다시 실행하면 남은 것만)")
        # position=k: 모델마다 진행 막대를 다른 줄에 → 세 줄이 각각 갱신됨
        await asyncio.gather(*(
            run_batch(instances, m, concurrency=args.concurrency, position=k, **kw) for k, (m, kw) in enumerate(runs)
        ))
        print("\n" * len(runs))  # 막대 아래로 커서 이동

    return 0 if analyze(runs, instances) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
