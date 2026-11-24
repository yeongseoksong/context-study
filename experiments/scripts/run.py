"""실험 실행 진입점. 여기 레지스트리(DATASETS, MODELS)만 고쳐서 데이터셋·모델을 갈아끼운다.

실행 (experiments/ 에서):
  # 내 PC (터널 scripts/tunnel.sh 필요)
  uv run python scripts/run.py                                   # 기본: 20문서 U자 × llama2-13b-chat (vLLM)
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

from harness import Dataset, Model, Ollama, SplitGold, UCurve, Vllm, main, two_hop_pairs

from context_study.task import LLAMA2_CHAT_SYSTEM_PROMPT

# ── 데이터셋 ──────────────────────────────────────────────────────────
DATASETS: dict[str, Dataset] = {
    "20docs": UCurve(n_docs=20),  # 노트북 02와 같은 문항 (uid 공유)
    # MuSiQue 2-hop (1252문항 중 문단 19개인 1250문항): 합친 정답 문단 1 + 방해 18
    "musique2hop": UCurve(n_docs=19, source="musique2hop"),
    # 같은 1250문항, 정답 문단 2개를 나눠 hop1·hop2 위치를 따로 (문서 20 = 정답 2 + 방해 18, 위치 쌍 26개)
    "musique2hop_split": SplitGold(hops=2, placements=two_hop_pairs()),
    # MuSiQue 3-hop (3hop1 체인 558 + 3hop2 합류 188 = 746문항). 지금은 여유 폭 점검: 기준선만.
    #   본 실험 때: musique3hop 에 positions=(0, 9, 17), musique3hop_split 에 placements=THREE_HOP_PLACEMENTS
    "musique3hop": UCurve(n_docs=18, positions=(), source="musique3hop"),   # closed-book + 합친 oracle
    "musique3hop_split": SplitGold(hops=3),                                 # 나눈 oracle 정방향 + 역방향
}

# ── 모델 ──────────────────────────────────────────────────────────────
MODELS: dict[str, Model] = {
    # vLLM (현재 서버 구성: GPU 0+1, 2+6, 5+7 → Caddy /llama2). 논문과 같은 조건: fp16, 기본 시스템 프롬프트, 4096 초과 skip
    "llama2-13b-chat": Vllm(route="/llama2/v1", offline_id="meta-llama/Llama-2-13b-chat-hf",
                            system=LLAMA2_CHAT_SYSTEM_PROMPT),
    # Ollama (예전 서버 구성 /g5 /g6 /g7, 지금은 서버에 없음 → 기존 결과 분석용: --analyze-only)
    "llama3.1:8b": Ollama("llama3.1:8b", route="/g5"),
    "qwen3:8b": Ollama("qwen3:8b", route="/g6", think=False),
    "gemma2:9b": Ollama("gemma2:9b", route="/g7"),
}

DEFAULT_MODELS = ["llama2-13b-chat"]

if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")  # 화면 없이 그래프를 파일로만 저장 (노트북에서 import 할 땐 적용 안 됨)
    sys.exit(main(DATASETS, MODELS, DEFAULT_MODELS))
