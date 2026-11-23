# context-study

Lost in the Middle (Liu et al., 2023) 재현: 정답 문서 위치별 정확도가 U자 곡선이 나오는지, 그리고 그게 최근 오픈 모델(llama3.1:8b, qwen3:8b, gemma2:9b)에서도 그런지 확인.

데이터: [nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle) `qa_data/` → `data/raw/litm/` (NQ-Open 2655문항).
프롬프트·메트릭(best_subspan_em)은 원 repo 그대로, greedy, max_tokens=100.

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
 "rows": [{"model": "...", "mode": "closedbook|oracle|sweep", "n_docs": 20,
           "gold_pos": 5, "acc": 0.8, "n": 200, "ci95": 0.055}]}
```
`gold_pos`는 1-indexed(논문 그래프와 동일), baseline은 `null`.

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

## 확장 실험 (TODO)
노트북에서 `Instance` 리스트만 새로 구성하면 `run_batch`/analysis 재사용.

| 실험 | 구성 |
|---|---|
| 정답 2개 | gold 문서 2개를 (i, j) 위치 grid에 배치 |
| 오답 문서 | gold + 오답을 주장하는 문서, 위치 교차 → 어느 쪽을 따르는지 |
| 문서 간 그래프 | multi-hop 체인(HotpotQA/2Wiki/MuSiQue), hop 간 거리·순서·위치 조작 |
