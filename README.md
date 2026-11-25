# context-study

Lost in the Middle (Liu et al., 2023) 재현: 정답 문서 위치별 정확도가 U자 곡선이 나오는지, 그리고 그게 최근 오픈 모델(llama3.1:8b, qwen3:8b, gemma2:9b)에서도 그런지 확인.

데이터: [nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle) `qa_data/` → `data/raw/litm/` (NQ-Open 2655문항).
프롬프트·메트릭(best_subspan_em)은 원 repo 그대로, greedy, max_tokens=100.

## 실험 현황

✅ 완료 · 🔄 진행 중 · ⬜ 시작 전 · ✖ 계획에서 제외. 위치는 1-indexed.
체크는 결과 파일 기준이다. 갱신할 때는 `cd experiments && uv run python scripts/status.py [--dataset ...] [--limit N]`로 확인한다.
"완료"는 모든 uid가 성공했거나, 컨텍스트 초과(4096 토큰)로 거절된 것을 뜻한다. 거절된 질문은 그 모델의 모든 조건에서 빠진다.

용어: **원본 문단** = MuSiQue 원래 형태처럼 hop 문단을 각각 독립 문서로 둔 것(코드 이름 `split`). **합친 문단** = hop 문단들을 `[Source k: 제목]` 블록으로 이어 붙여 문서 하나로 만든 가공 버전.

### 실험 목록

| | 실험 | `--dataset` | 조건 | 문항 | 호출 수 / 모델 | Llama-2-13b-chat (vLLM) | llama3.1·qwen3·gemma2 (Ollama) |
|---|---|---|---|---|---|---|---|
| 재현 | NQ 20문서 U자 | `20docs` | closed-book, oracle, 정답 위치 1–20 | NQ 1000 (`--limit 1000`) | 22,000 | ✅ U자 재현 (978문항, primacy +0.05, recency +0.11) | ⬜ (100문항만 ✅) |
| A | MuSiQue 2-hop, 정답 문단 **합침** (U자) | `musique2hop` | closed-book, oracle(합친 1문서), 위치 1–19 | 2-hop 1250 | 26,250 | ✅ U자 재현 (1169문항, primacy +0.03, recency +0.23) [그래프](results/litm/plots/u_curve_musique2hop_19docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | ⬜ |
| A | MuSiQue 2-hop, 정답 문단 **원본대로 2개** (hop1·hop2 위치 따로) | `musique2hop_split` | oracle(정방향), oracle_rev, 위치 쌍 26개 (아래 표) | 2-hop 1250 (같은 질문) | 36,250 | ✅ 순서 효과 +0.027 [+0.018, +0.037] (1174문항) [히트맵](results/litm/plots/pair_heatmap_musique2hop_split_20docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | ⬜ |
| C-0 | 3-hop 여유 폭 점검: 합친 쪽 | `musique3hop` | closed-book, oracle(합친 1문서) | 3-hop 746 (체인 558 + 합류 188) | 1,492 | ✅ closed-book 0.06, oracle 0.64 | ⬜ |
| C-0 | 3-hop 여유 폭 점검: 원본 문단 쪽 | `musique3hop_split` | oracle(hop1→2→3), oracle_rev(hop3→2→1) | 3-hop 746 | 2,238 (closed-book 공유) | ✅ oracle 0.61, 역순 0.57 → 여유 폭 충분, C 진행 [기준선](results/litm/plots/baselines_musique_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | ⬜ |
| C-1 | 3-hop 합친 문단 위치 | | 위치 1, 10, 18 | | | ✖ 제외 (거리 문제는 2-hop에서 답이 나옴) | ✖ |
| C-2 | 3-hop 원본 문단, 세 자리 {1,10,20} 순열 | `musique3hop_split` | 순열 6개 (아래 표) | 3-hop 746 | +4,476 | ✅ 답 문서 맨 뒤 +0.146 [+0.119, +0.172], 추론 순서 −0.010 (효과 없음), 636문항 [그래프](results/litm/plots/permutations_musique3hop_split_20docs_q746_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | ⬜ |
| B | 오답을 주장하는 문서 | | | | | ✖ 제외 | ✖ |

C-0 판단 기준은 "3-hop의 원본 oracle이 0.3 미만이면 C를 2-hop으로 한정"이었다. 결과는 0.61(3hop1 0.65, 3hop2 0.50)이라 C-2를 진행한다. C-1과 원래 배치 12개는 거리 문제가 2-hop에서 "효과 없음"으로 나왔으므로 제외하고, C-2는 순열 6개로 줄였다.

### 그래프

실험별 그래프는 `run.py --analyze-only`가, 실험 간 비교 그래프는 `uv run python scripts/compare_plots.py`가 `results/litm/plots/`에 그린다.

| 그래프 | 내용 |
|---|---|
| [NQ U자](results/litm/plots/u_curve_20docs_q1000_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | 재현: 정답 위치 1–20 |
| [MuSiQue 2-hop U자](results/litm/plots/u_curve_musique2hop_19docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | 합친 정답 문단 위치 1–19. NQ보다 recency가 훨씬 크다 (+0.23) |
| [2-hop 위치 쌍 히트맵](results/litm/plots/pair_heatmap_musique2hop_split_20docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | hop1 × hop2 위치. hop2(답이 든 문서)가 20번일 때 밝다 |
| [hop별 위치 효과](results/litm/plots/hop_position_musique2hop_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | hop1만, hop2만 위치를 바꿀 때 + 합친 문단 U자 |
| [최약 고리 vs 거리](results/litm/plots/weakest_link_musique2hop_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | 배치마다 '가장 안 보이는 근거'의 정확도 vs 실제 정확도, 색 = 거리 |
| [MuSiQue 기준선](results/litm/plots/baselines_musique_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | closed-book / 합친 oracle / 원본 oracle 정방향·역순 × 2-hop, 3hop1, 3hop2 |
| [3-hop 순열](results/litm/plots/permutations_musique3hop_split_20docs_q746_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | hop3(답 문서) 위치 × hop1·hop2 순서. 답 문서가 20번일 때만 높다 |

### A: 2-hop 위치 쌍 26개 (`harness.two_hop_pairs`)

| 묶음 | (hop1, hop2) | 개수 |
|---|---|---|
| 격자 | {1, 5, 10, 15, 20} 중 서로 다른 두 자리, 순서 포함 | 20 |
| 인접 (합친 문단에 가장 가까운 배치) | (1,2) (2,1) (10,11) (11,10) (19,20) (20,19) | 6 |

판정: 순서 효과 = 같은 두 자리에서 (hop1이 앞) − (hop2가 앞). 질문끼리 짝지은 bootstrap 95% CI를 쓴다(`analysis.order_test`).
그래프: hop1 위치 × hop2 위치 히트맵.

### C-2: 3-hop 세 자리 순열 6개 (`harness.three_hop_permutations`)

2-hop 결과에서 "답이 든 문서(마지막 hop)가 끝에 있으면 정확도가 높다"는 패턴이 나왔다. 그런데 2-hop 설계에서는 답 문서가 끝에 있으면 hop1이 항상 그 앞에 있다. 그래서 "답 문서 위치" 효과와 "추론 순서대로 놓임" 효과를 가를 수 없었다.

3-hop에서 세 자리 {1, 10, 20}의 순열 6개를 모두 쓰면 둘을 가를 수 있다. 자리 집합이 같으므로 근거 간 거리와 "가장 안 보이는 근거"(Weakest Link)는 모든 배치에서 같다. 달라지는 것은 어느 hop이 어느 자리에 있느냐뿐이다.

| hop3(답 문서) 위치 | hop1이 hop2 앞 | hop2가 hop1 앞 |
|---|---|---|
| 20 | (1,10,20) 완전 정방향 | (10,1,20) |
| 10 | (1,20,10) | (20,1,10) |
| 1 | (10,20,1) | (20,10,1) 완전 역방향 |

판정(`analysis.permutation_test`)은 질문끼리 짝지은 차이와 bootstrap 95% CI로 한다. 전체, 3hop1(체인), 3hop2(합류)로 나눠 본다.

| 비교 | 정의 | 가르는 것 |
|---|---|---|
| `answer_at_end` | hop3가 20인 배치 − 나머지 | 답 문서 recency |
| `hop1_first` | hop1이 hop2 앞인 배치 − 뒤인 배치 | 추론 순서 (앞 두 단계) |
| `forward_vs_rev` | (1,10,20) − (20,10,1) | 순서 전체 |

그래프: hop3 위치(x) × hop1·hop2 순서(막대)이고, 가로선은 같은 질문 유형의 oracle, 역순 oracle, closed-book이다.

### 그래프

실험별 그래프는 `run.py --analyze-only`가, 실험 간 비교 그래프는 `uv run python scripts/compare_plots.py`가 `results/litm/plots/`에 그린다.

| 그래프 | 내용 |
|---|---|
| [NQ U자](results/litm/plots/u_curve_20docs_q1000_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | 재현: 정답 위치 1–20 |
| [MuSiQue 2-hop U자](results/litm/plots/u_curve_musique2hop_19docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | 합친 정답 문단 위치 1–19. NQ보다 recency가 훨씬 크다 (+0.23) |
| [2-hop 위치 쌍 히트맵](results/litm/plots/pair_heatmap_musique2hop_split_20docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | hop1 × hop2 위치. hop2(답이 든 문서)가 20번일 때 밝다 |
| [hop별 위치 효과](results/litm/plots/hop_position_musique2hop_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | hop1만, hop2만 위치를 바꿀 때 + 합친 문단 U자 |
| [최약 고리 vs 거리](results/litm/plots/weakest_link_musique2hop_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | 배치마다 '가장 안 보이는 근거'의 정확도 vs 실제 정확도, 색 = 거리 |
| [MuSiQue 기준선](results/litm/plots/baselines_musique_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png) | closed-book / 합친 oracle / 원본 oracle 정방향·역순 × 2-hop, 3hop1, 3hop2 |

### A: 2-hop 위치 쌍 26개 (`harness.two_hop_pairs`)

| 묶음 | (hop1, hop2) | 개수 |
|---|---|---|
| 격자 | {1, 5, 10, 15, 20} 중 서로 다른 두 자리, 순서 포함 | 20 |
| 인접 (합친 문단에 가장 가까운 배치) | (1,2) (2,1) (10,11) (11,10) (19,20) (20,19) | 6 |

판정: 순서 효과 = 같은 두 자리에서 (hop1이 앞) − (hop2가 앞). 질문끼리 짝지은 bootstrap 95% CI를 쓴다(`analysis.order_test`).
그래프: hop1 위치 × hop2 위치 히트맵.

### C: 3-hop 배치 12개 (`harness.THREE_HOP_PLACEMENTS`)

선행 연구가 충돌한다. Baker et al. 2024는 근거 사이 **거리**가 중요하다고 보고, Weakest Link(ACL 2026, MuSiQue)는 **가장 안 보이는 근거의 절대 위치**만 중요하다고 본다. 아래 배치는 두 가설이 서로 다른 결과를 예측하도록 골랐다.

| 묶음 | (hop1, hop2, hop3) | 거리 | 가장 안 보이는 근거 | 무엇을 가르나 |
|---|---|---|---|---|
| 붙여서 | (1,2,3) (9,10,11) (18,19,20) | 작음 | 처음 / **가운데** / 끝 | 붙어 있어도 가운데면 떨어지나 |
| 양 끝 | (1,2,20) (1,19,20) | **큼** | 처음·끝 | **(1,2,20) vs (9,10,11)**: 거리 가설이 맞으면 (9,10,11)이, 최약 고리 가설이 맞으면 (1,2,20)이 높다 |
| 퍼뜨려서 | (1,10,20) | 큼 | 가운데 | |
| 가운데 한 개 | (10,1,20) (1,20,10) + (1,10,20) | 큼 | hop k만 가운데 | 어느 hop이 가운데 있을 때 가장 크게 떨어지나 |
| 역순 | (3,2,1) (11,10,9) (20,19,18) (20,10,1) | 같음 | 같음 | 추론 순서 효과 |

분석은 3hop1(체인)과 3hop2(합류)를 나눠서 한다(`cond_hop_type`). 합류형은 hop1과 hop2가 서로 독립이라 순서 효과가 작을 것으로 예측한다.

## 구조
```
experiments/              Python (uv 프로젝트): src/context_study, jupyter/, .env
data/raw/                 원본 데이터셋 (gitignore)
results/
  litm/<model>.jsonl      모델 원본 출력 (source of truth, resume용)
  summary/litm.json       웹(리뷰 페이지)이 읽는 집계 — export_summary()가 생성
experiments/scripts/tunnel.sh         연구실 서버 SSH 터널
server/                   연구실 서버의 docker-compose.yaml, Caddyfile 원본
```
웹은 `results/summary/*.json`만 읽고 원본 JSONL은 읽지 않음.

## 연구실 서버 구성

모델은 연구실 서버(`223.194.92.152`, SSH 포트 `1022`)의 Ollama에서 돌린다. **서버 포트는 외부에서 막혀 있어서 SSH 터널을 거쳐야 한다.**

```
내 PC localhost:11435 ──SSH 터널(:1022)──▶ 서버 :22222 (Caddy)
                                              ├─ /g5 → ollama-g5 (GPU 5) llama3.1:8b
                                              ├─ /g6 → ollama-g6 (GPU 6) qwen3:8b
                                              └─ /g7 → ollama-g7 (GPU 7) gemma2:9b
```

- GPU 1장당 Ollama 컨테이너 1개, 모델 1개. 세 모델이 서로 GPU를 뺏지 않고 동시에 돈다.
- Caddy가 포트 하나(22222)로 받아서 **경로 prefix**(`/g5` …)로 각 Ollama에 넘긴다. 그래서 노트북에서 모델마다 `api_base`가 다르다:
  ```python
  MODELS = {
      "llama3.1:8b": "http://localhost:11435/g5",
      "qwen3:8b":    "http://localhost:11435/g6",
      "gemma2:9b":   "http://localhost:11435/g7",
  }
  ```
- `docker compose up` 때 `warmup` 서비스가 각 모델을 자기 GPU에 미리 올린다 (`num_ctx=8192`, 언로드 안 함).
- 모델/GPU 배정을 바꿀 땐 **세 곳을 같이** 고친다: `server/docker-compose.yaml`(서비스 + warmup `PRELOAD`), `server/Caddyfile`, 노트북 `MODELS`.
- 서버 반영:
  ```bash
  scp -P 1022 server/docker-compose.yaml server/Caddyfile <user>@223.194.92.152:~/compose/
  ssh -p 1022 <user>@223.194.92.152 'cd ~/compose && docker compose up -d --remove-orphans'
  ```

## 실행

### 1. 처음 한 번
```bash
cd experiments && uv sync
cp .env.example .env            # LAB_SSH_USER 를 본인 서버 계정으로
ssh-copy-id -p 1022 <user>@223.194.92.152   # (선택) 터널 띄울 때 비밀번호 생략
```
데이터 (`data/raw/litm`, 245MB): **처음 실행 때 자동으로 받는다** (`data.ensure_qa_data`, git 필요). 수동으로 받으려면:
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/nelson-liu/lost-in-the-middle.git data/raw/litm \
  && git -C data/raw/litm sparse-checkout set qa_data src/lost_in_the_middle/prompts
```

### 2. 매번: 터널 띄우기 (별도 터미널, 켜둔 채로)
```bash
experiments/scripts/tunnel.sh               # 비밀번호 입력 후 아무 출력 없이 대기하면 정상. 종료는 Ctrl+C
```
확인 (다른 터미널):
```bash
for g in g5 g6 g7; do curl -s localhost:11435/$g/api/ps | head -c 120; echo; done
```
세 줄 모두 모델 정보가 나오면 OK. 빈 줄이면 터널이 죽은 것 → 다시 띄운다.

### 3. 노트북
| 노트북 | 내용 |
|---|---|
| [02_u_curve_current_models.ipynb](experiments/jupyter/02_u_curve_current_models.ipynb) | **메인 실험**: 세 모델 × 20문서 × 정답 위치 1~20 + closed-book/oracle → U자 판정 |
| [01_reproduce_litm.ipynb](experiments/jupyter/01_reproduce_litm.ipynb) | 조건별로 골라 돌리는 작업용 노트북 (10/30문서, 논문 위치 등) |

위에서부터 순서대로 실행. 실험 설정(모델, 문항 수, 조건, 위치)은 노트북 첫 셀에서 정하고, `src/`는 재사용 부품만 제공.

- 결과는 `results/litm/<model>.jsonl`에 append. **중간에 끊겨도(터널 끊김 등) 같은 셀을 다시 실행하면 남은/실패한 문항만** 호출
- 같은 `SEED` → 모든 조건·모델에서 같은 질문 집합
- `think: false`: Qwen3가 100토큰을 thinking에 다 써서 빈 답이 나오는 것 방지
- `num_ctx: 8192`: Ollama가 긴 프롬프트를 경고 없이 자르는 것 방지 (`check_setup`이 점검)
- `CONCURRENCY`(노트북) = 서버 `OLLAMA_NUM_PARALLEL`(compose, 현재 4)

### 스크립트로 돌리기 (서버에서 직접, PC 꺼도 계속 실행)
[experiments/scripts/run_u_curve.py](experiments/scripts/run_u_curve.py)는 노트북 02와 같은 실험 (같은 uid → 결과 파일 공유, 서로 이어서 실행 가능). 설정을 바꾸면 두 곳을 같이 바꾼다.
```bash
# 서버에서 (터널 불필요: Caddy에 직접), tmux 안에서 실행 → Ctrl+B, D 로 빠져나와도 계속 돔
ssh -p 1022 <user>@223.194.92.152
tmux new -s litm
cd ~/context-study/experiments && uv sync
uv run python scripts/run_u_curve.py --api http://localhost:22222

# 내 PC에서 (터널 필요, experiments/ 에서)
uv run python scripts/run_u_curve.py
# 모델 호출 없이 쌓인 결과로 표·그래프·U자 판정만
uv run python scripts/run_u_curve.py --analyze-only
```
서버에 코드가 있어야 한다 (git clone; 데이터는 첫 실행 때 자동으로 받음). 서버에서 돌린 결과(`results/litm/*.jsonl`)는 서버 쪽 파일에 쌓이므로, 끝나면 커밋·푸시하거나 내 PC로 복사해 온다. 그 사이 내 PC에서 같은 모델 실험을 돌리지 말 것 (결과 파일이 갈라짐).

### 문제 해결
| 증상 | 원인 / 해결 |
|---|---|
| `Connection refused` / `Connection timed out` | 터널이 꺼짐 → `experiments/scripts/tunnel.sh` 다시 |
| `.env`를 고쳤는데 반영 안 됨 | `load_dotenv`는 이미 설정된 변수를 덮어쓰지 않음 → 커널 재시작 |
| 빈 답 / `check_setup` 실패 | qwen3에 `think=False` 누락, 또는 `num_ctx` 누락 |
| 첫 요청만 느림 | 서버 재시작 후 모델이 아직 안 올라감 → 자동으로 올라감 (또는 서버에서 `docker compose up warmup`) |

## U자 판정 (`u_shape_test`)
`primacy` = acc(처음) − acc(가운데 1/3 평균), `recency` = acc(끝) − acc(가운데). 모든 위치에 같은 질문을 쓰므로 질문 단위 paired bootstrap으로 95% CI. 두 CI 하한이 모두 0보다 크면 U자.

## summary/litm.json 형식
```json
{"experiment": "lost-in-the-middle", "metric": "best_subspan_em", "generated_at": "...",
 "rows": [{"dataset": "litm|musique2hop|musique2hop_split|...", "model": "...",
           "mode": "closedbook|oracle|oracle_rev|sweep", "n_docs": 20,
           "gold_pos": 5, "gold_pos2": null, "gold_pos3": null, "acc": 0.8, "n": 200, "ci95": 0.055}]}
```
`dataset`은 uid 접두사. 위치는 1-indexed(논문 그래프와 동일), baseline은 `null`. `gold_pos2`·`gold_pos3`는 정답 문단을 원본대로 hop별 문서로 둔 실험의 hop2·hop3 위치.

## 코드 (experiments/src/context_study)
역할별 3계층. 의존은 위 → 아래 한 방향 (데이터 계층은 다른 계층을 모름).

| 계층 | file | 내용 |
|---|---|---|
| 설정 | `paths.py` | 경로 (`QA_DIR`, `RESULTS_DIR`, `SUMMARY_PATH`) |
| 데이터 | `data.py` | `Instance`, `load_with_gold_at`, `PAPER_GOLD_POSITIONS` |
| | `task.py` | 프롬프트(`build_prompt`), 채점(`best_subspan_em`) — 논문 원문 그대로, 바꾸지 말 것 |
| 실험 | `llm.py` | 모델 호출(`call_llm`), 서버 점검(`check_setup`) |
| | `runner.py` | `run_batch`: 호출 → 채점 → 기록 조율, 이어서 실행 |
| 결과 | `store.py` | 결과 jsonl 형식, 읽기/쓰기(`results_path`, `load_results`, 완료 uid) |
| | `analysis.py` | 조건·위치별 정확도 + 95% CI, `u_shape_test` (DataFrame → DataFrame) |
| | `report.py` | U자 곡선 그래프(`plot_u_curve`), 요약 JSON(`export_summary`) |
