"""U자 곡선 실험 — Llama-2-13b-chat (vLLM, 논문과 같은 조건)

질문: 논문 TACL판 부록 E에서 U자가 보고된 Llama-2-13B-chat으로 우리 파이프라인이 U자를 재현하는가?
      (양성 대조군: 재현되면 최신 모델이 평평한 건 파이프라인 문제가 아니라 모델 차이)
설계: run_u_curve.py 와 같은 문항 (build_instances 재사용 → 같은 uid·같은 질문)
      closed-book + oracle + 20문서 × 정답 위치 1~20, 조건당 --limit 문항.
논문과 맞춘 것 (data/raw/litm/scripts/get_qa_responses_from_llama_2.py):
  - HF 원본 fp16 가중치, vLLM 서빙, greedy, max_tokens=100
  - Llama-2 기본 시스템 프롬프트 (task.LLAMA2_CHAT_SYSTEM_PROMPT)
  - 4096 토큰을 넘는 문항은 건너뜀: vLLM(--max-model-len 4096)이 거절 → 그 질문은 모든 조건에서 분석 제외
    (우리 기준은 프롬프트+100 > 4096 이라 논문보다 아주 약간 엄격)

서버: server/docker-compose.yaml 의 vLLM 3개를 Caddy /llama2 가 분산.
실행 (experiments/ 에서):
  # 내 PC (터널 scripts/tunnel.sh 필요)
  uv run python scripts/run_u_curve_llama2.py
  # 연구실 서버에서 직접
  uv run python scripts/run_u_curve_llama2.py --api http://localhost:22222
  # 쌓인 결과로 분석만
  uv run python scripts/run_u_curve_llama2.py --analyze-only

결과: results/litm/hosted_vllm_<HF 모델 ID>.jsonl  (가중치 출처마다 파일이 따로: 미러 / meta-llama 공식)
      results/litm/u_curve_llama2.png, results/summary/litm.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.request

import matplotlib

matplotlib.use("Agg")

import pandas as pd
from dotenv import load_dotenv

from context_study.analysis import accuracy_by_position, accuracy_table, u_shape_test
from context_study.data import Instance
from context_study.llm import check_setup
from context_study.paths import EXPERIMENTS_DIR, RESULTS_DIR
from context_study.report import export_summary, plot_u_curve
from context_study.runner import run_batch
from context_study.store import failed_uids, load_results, results_path
from context_study.task import LLAMA2_CHAT_SYSTEM_PROMPT
from run_u_curve import N_DOCS, build_instances  # 같은 문항 정의 (scripts/ 가 sys.path[0])

ROUTE = "/llama2/v1"   # Caddyfile
REPLICAS = 3           # vLLM 컨테이너 수 (docker-compose.yaml)
# vLLM 이 4096 초과 요청을 거절할 때의 에러 (원문 메시지 또는 LiteLLM 이 바꾼 예외 이름)
OVERFLOW = ("maximum context length", "ContextWindowExceeded")


def served_model(api_base: str) -> str:
    """vLLM /v1/models 의 대표 이름 = HF 모델 ID (compose 의 --served-model-name 첫 값)."""
    with urllib.request.urlopen(f"{api_base}/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def analyze(model: str, instances: list[Instance]) -> bool:
    """결과 표·그래프·U자 판정. 다 끝났으면 True."""
    path = results_path(model)
    if not path.exists():
        print("결과 파일 없음:", path)
        return False
    want = {i.uid for i in instances}
    over = {u for u, e in failed_uids(path).items() if u in want and any(k in e for k in OVERFLOW)}
    over_q = {i.condition["q_idx"] for i in instances if i.uid in over}

    df = load_results([path])
    df = df[df["uid"].isin(want)]
    got = set(df["uid"])
    missing = want - got - over
    print(f"\n== 완료 점검  {model}")
    print(f"  성공 {len(got)} + 4096 초과로 거절 {len(over)} / {len(want)}"
          + ("" if not missing else f"  ← 미완료 {len(missing)}: 다시 실행하면 남은 것만"))
    if over_q:
        print(f"  4096 초과 질문 {len(over_q)}개 (/{len({i.condition['q_idx'] for i in instances})}) → 모든 조건에서 제외 (논문: 20/2655)")
        df = df[~df["cond_q_idx"].isin(over_q)]

    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print("\n== 조건별 정확도")
        print(accuracy_table(df).round(3))
    plot_u_curve(df, accuracy_by_position(df), RESULTS_DIR / "u_curve_llama2.png")

    if missing:
        print("\n(미완료라 U자 판정은 건너뜀)")
        return False
    print("\n== U자 판정  (primacy = 처음 - 가운데, recency = 끝 - 가운데, [95% CI], 두 하한 > 0 이면 U자)")
    for r in u_shape_test(df, N_DOCS).itertuples():
        verdict = "U자 재현" if r.u_shape else ("primacy만" if r.primacy_lo > 0 else "recency만" if r.recency_lo > 0 else "U자 아님")
        print(f"  {r.model} (질문 {r.n_q}개)\n  처음 {r.acc_first:.2f} | 가운데({r.middle}) {r.acc_middle:.2f} | 끝 {r.acc_last:.2f}"
              f"  → primacy {r.primacy:+.2f} [{r.primacy_lo:+.2f}, {r.primacy_hi:+.2f}],"
              f" recency {r.recency:+.2f} [{r.recency_lo:+.2f}, {r.recency_hi:+.2f}]  ⇒ {verdict}")
    print("  논문(13B-chat): U자, 최악 위치에서 약 10포인트 하락")
    export_summary()
    return True


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--api", default=os.getenv("LAB_API", "http://localhost:11435"),
                    help="Caddy 주소. 내 PC(터널): http://localhost:11435 (기본), 서버에서 직접: http://localhost:22222")
    ap.add_argument("--limit", type=int, default=100, help="조건당 문항 수 (기본 100, 전체 2655). 논문 효과(~10pt) 판정엔 500 권장")
    ap.add_argument("--concurrency", type=int, default=10 * REPLICAS,
                    help=f"동시 요청 수 (기본 {10 * REPLICAS} = vLLM {REPLICAS}개 × 10). 초과분은 vLLM 대기열에서 기다림")
    ap.add_argument("--timeout", type=float, default=300, help="요청당 제한(초). 대기열 시간 포함")
    ap.add_argument("--analyze-only", action="store_true", help="모델 호출 없이 쌓인 결과로 분석만")
    args = ap.parse_args()

    load_dotenv(EXPERIMENTS_DIR / ".env")
    api_base = args.api + ROUTE
    instances = build_instances(args.limit)

    # 모델 이름은 서버에서 읽음 → 가중치 출처(미러/공식)마다 결과 파일이 따로 생김
    try:
        model = f"hosted_vllm/{served_model(api_base)}"
    except OSError as e:
        if not args.analyze_only:
            print(f"서버 연결 실패 ({api_base}/models): {e}\n터널/서버 상태 확인 (curl {api_base}/models)")
            return 1
        model = os.getenv("LLAMA2_MODEL", "hosted_vllm/meta-llama/Llama-2-13b-chat-hf")
    print("모델:", model, "→", results_path(model).name)

    if not args.analyze_only:
        kw = {"api_base": api_base, "system": LLAMA2_CHAT_SYSTEM_PROMPT, "timeout": args.timeout}
        print(f"\n== 서버 점검 ({api_base})")
        await check_setup(model, long_docs=N_DOCS, **kw)
        # 이미 4096 초과로 거절된 문항은 다시 보내지 않음 (매번 거절되므로)
        over = {u for u, e in failed_uids(results_path(model)).items() if any(k in e for k in OVERFLOW)}
        todo = [i for i in instances if i.uid not in over]
        print(f"\n== 실행 (동시 {args.concurrency}, 4096 초과로 건너뜀 {len(instances) - len(todo)}, 중단해도 다시 실행하면 남은 것만)")
        await run_batch(todo, model, concurrency=args.concurrency, **kw)

    return 0 if analyze(model, instances) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
