"""실험 실행 진입점. 여기 레지스트리(DATASETS, MODELS)만 고쳐서 데이터셋·모델을 갈아끼운다.

실행 (experiments/ 에서):
  # 내 PC (터널 scripts/tunnel.sh 필요)
  uv run python scripts/run.py                                   # 기본: 20문서 U자 × llama3.1-8b-instruct (vLLM)
  # 연구실 서버에서 직접
  uv run python scripts/run.py --api http://localhost:22222 --limit 500
  # 모델/데이터셋 고르기
  uv run python scripts/run.py --models llama2-13b-chat llama3.1:8b --dataset 20docs
  # 쌓인 결과로 분석만 (서버 연결 불필요)
  uv run python scripts/run.py --models llama3.1:8b qwen3:8b gemma2:9b --analyze-only

새 데이터셋: harness.Dataset 인터페이스(name, max_docs, build, analyze)를 구현해 DATASETS 에 추가.
새 모델: harness.Ollama / harness.Vllm (또는 Model 인터페이스 구현)을 MODELS 에 추가.
서버에 실제로 떠 있는 모델·경로는 server/docker-compose.yaml + Caddyfile 과 맞출 것.
"""

from __future__ import annotations

import sys

from harness import Dataset, Model, Ollama, SplitGold, ThreeHopEnd, UCurve, Vllm, main, three_hop_permutations, two_hop_pairs

from context_study.task import LLAMA2_CHAT_SYSTEM_PROMPT

# ── 데이터셋 ──────────────────────────────────────────────────────────
DATASETS: dict[str, Dataset] = {
    "20docs": UCurve(n_docs=20),  # 노트북 02와 같은 문항 (uid 공유)
    # MuSiQue 2-hop (1252문항 중 문단 19개인 1250문항): 합친 정답 문단 1 + 방해 18
    "musique2hop": UCurve(n_docs=19, source="musique2hop"),
    # 같은 1250문항, 정답 문단 2개를 나눠 hop1·hop2 위치를 따로 (문서 20 = 정답 2 + 방해 18, 위치 쌍 26개)
    "musique2hop_split": SplitGold(hops=2, placements=two_hop_pairs()),
    # MuSiQue 3-hop (3hop1 체인 558 + 3hop2 합류 188 = 746문항).
    "musique3hop": UCurve(n_docs=18, positions=(), source="musique3hop"),   # closed-book + 합친 oracle (C-0)
    # 나눈 oracle 정방향·역방향 (C-0) + 세 자리 {1,10,20} 순열 6개 (C-2)
    "musique3hop_split": SplitGold(hops=3, placements=three_hop_permutations()),
    # 세 근거를 맨 끝 {18,19,20} 에 모은 순열 6개 vs 위의 고르게 놓은 6개 (C-3). 이미 돌린 모델은 새 6개만 호출
    "musique3hop_end": ThreeHopEnd(),
}

# ── 모델 ──────────────────────────────────────────────────────────────
MODELS: dict[str, Model] = {
    # vLLM Llama-3.1-8B-Instruct (현재 서버 구성: GPU 0,1,2,5,6,7 한 장씩 6개 → Caddy /llama31).
    #   시스템 프롬프트 없음 (공식 채팅 템플릿만), fp16, 컨텍스트 8192. 6개 복제본이라 동시 요청을 늘림
    "llama3.1-8b-instruct": Vllm(route="/llama31/v1", offline_id="meta-llama/Llama-3.1-8B-Instruct", concurrency=60),
    # vLLM Llama-2-13b-chat (GPU 0+1, 2+6, 5+7 → Caddy /llama2). 서버에서 profile llama2 로 켰을 때만 동작
    #   논문과 같은 조건: fp16, 기본 시스템 프롬프트, 4096 초과 skip
    "llama2-13b-chat": Vllm(route="/llama2/v1", offline_id="meta-llama/Llama-2-13b-chat-hf",
                            system=LLAMA2_CHAT_SYSTEM_PROMPT),
    # vLLM Qwen 두 세대 (profile qwen: Qwen2.5-7B GPU 0,1,2 / Qwen3-8B GPU 5,6,7, 한 장씩 3개씩 → Caddy /qwen25, /qwen3).
    #   Llama-2 → Llama-3.1 처럼 같은 계열의 구·신세대 쌍. 시스템 프롬프트는 주지 않음
    #   (Qwen2.5 템플릿은 이때 "You are Qwen, created by Alibaba Cloud..." 를 자동으로 넣음). fp16, 컨텍스트 8192
    "qwen2.5-7b-instruct": Vllm(route="/qwen25/v1", offline_id="Qwen/Qwen2.5-7B-Instruct", concurrency=30),
    #   Qwen3 는 thinking 을 꺼야 함. 켜져 있으면 100토큰을 추론에 다 써서 답이 비거나 <think> 가 섞임
    "qwen3-8b": Vllm(route="/qwen3/v1", offline_id="Qwen/Qwen3-8B", concurrency=30,
                     extra_body={"chat_template_kwargs": {"enable_thinking": False}}),
    # Ollama (예전 서버 구성 /g5 /g6 /g7, 지금은 서버에 없음 → 기존 결과 분석용: --analyze-only)
    "llama3.1:8b": Ollama("llama3.1:8b", route="/g5"),
    "qwen3:8b": Ollama("qwen3:8b", route="/g6", think=False),
    "gemma2:9b": Ollama("gemma2:9b", route="/g7"),
}

DEFAULT_MODELS = ["qwen2.5-7b-instruct", "qwen3-8b"]  # 지금 서버에 떠 있는 모델 (profile qwen)

if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")  # 화면 없이 그래프를 파일로만 저장 (노트북에서 import 할 땐 적용 안 됨)
    sys.exit(main(DATASETS, MODELS, DEFAULT_MODELS))
