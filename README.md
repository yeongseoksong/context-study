# context-study

Lost in the Middle (Liu et al., 2023) 재현: 정답 문서 위치별 정확도가 U자 곡선이 나오는지 확인.

데이터: [nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle) `qa_data/` → `data/raw/litm/` (NQ-Open 2655문항).
프롬프트·메트릭(best_subspan_em)은 원 repo 그대로, greedy, max_tokens=100.

## 구조
```
experiments/              Python (uv 프로젝트): src/context_study, jupyter/, .env (API 키, OLLAMA_API_BASE)
data/raw/                 원본 데이터셋 (gitignore)
results/
  litm/<model>.jsonl      모델 원본 출력 (source of truth, resume용)
  summary/litm.json       웹(리뷰 페이지)이 읽는 집계 — export_summary()가 생성
```
웹은 `results/summary/*.json`만 읽고 원본 JSONL은 읽지 않음.

## 실행
```bash
cd experiments && uv sync
ssh -N -L 11435:localhost:11434 <user>@<lab-server>      # 연구실 서버 (별도 터미널)
echo 'OLLAMA_API_BASE=http://localhost:11435' >> .env

uv run litm-run --model ollama_chat/qwen3:8b --n-docs 20 --limit 200 --closedbook --oracle \
    --extra '{"think": false, "num_ctx": 8192}'
```
또는 [experiments/jupyter/01_reproduce_litm.ipynb](experiments/jupyter/01_reproduce_litm.ipynb) — 조건별(closed-book / oracle / 위치 sweep) 실행 + U-curve.

- `think: false`: Qwen3가 100토큰을 thinking에 다 써서 빈 답이 나오는 것 방지
- `num_ctx: 8192`: Ollama가 긴 프롬프트를 경고 없이 자르는 것 방지
- 시작할 때 `check_setup`이 위 두 문제를 자동 점검, 끝나면 `results/summary/litm.json` 갱신
- 결과는 `results/litm/<model>.jsonl`에 append, 재실행 시 남은 것만 호출
- `--limit`은 seed 고정 → 모든 조건에서 같은 질문 집합
- `--concurrency`는 서버의 `OLLAMA_NUM_PARALLEL` 이하로

## summary/litm.json 형식
```json
{"experiment": "lost-in-the-middle", "metric": "best_subspan_em", "generated_at": "...",
 "rows": [{"model": "...", "mode": "closedbook|oracle|sweep", "n_docs": 20,
           "gold_pos": 5, "acc": 0.8, "n": 200, "ci95": 0.055}]}
```
`gold_pos`는 1-indexed(논문 그래프와 동일), baseline은 `null`.

## 코드 (experiments/src/context_study)
| file | |
|---|---|
| `litm.py` | 데이터 로드, 프롬프트, 메트릭, 조건 구성 (sweep / closed-book / oracle) |
| `runner.py` | LiteLLM 호출, resumable 실행, check_setup, CLI |
| `analysis.py` | 조건·위치별 정확도 + 95% CI, U-curve, summary export |

## 확장 실험 (TODO)
`Instance` 리스트를 만드는 함수만 추가하면 runner/analysis 재사용.

| 실험 | 구성 |
|---|---|
| 정답 2개 | gold 문서 2개를 (i, j) 위치 grid에 배치 |
| 오답 문서 | gold + 오답을 주장하는 문서, 위치 교차 → 어느 쪽을 따르는지 |
| 문서 간 그래프 | multi-hop 체인(HotpotQA/2Wiki/MuSiQue), hop 간 거리·순서·위치 조작 |
