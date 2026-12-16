"""실험 스크립트 공통 틀: 데이터셋(Dataset)과 모델(Model)만 갈아끼우고 실행·분석·CLI는 여기서 공통으로.

    Dataset  어떤 문항을 만들지   build(limit) -> list[Instance], name, max_docs
    Model    어떤 서버/모델로 부를지  resolve(api) -> ModelRun(litellm 모델명, kwargs, 동시 요청 수)

구체적인 데이터셋·모델 목록은 run.py 에 있다 (새 실험 = run.py 에 Dataset/Model 하나 추가).
src/context_study 의 부품(load_with_gold_at, run_batch, check_setup, analysis, report)만 조합하고,
src/ 에는 실험 설정·CLI를 두지 않는다 (CLAUDE.md).
"""

from __future__ import annotations

import argparse
import itertools
import asyncio
import json
import os
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, ClassVar, Protocol

import pandas as pd
from dotenv import load_dotenv

from context_study.analysis import (
    accuracy_by_position,
    accuracy_table,
    end_cluster_test,
    hop_position_effect,
    order_test,
    pair_accuracy,
    permutation_accuracy,
    permutation_test,
    u_shape_test,
)
from context_study.data import GOLD_POS_KEYS, Instance, load_musique_merged_at, load_musique_split_at, load_with_gold_at, musique_n_docs
from context_study.llm import check_setup
from context_study.paths import EXPERIMENTS_DIR, RESULTS_DIR
from context_study.report import export_summary, plot_end_cluster, plot_pair_heatmap, plot_permutations, plot_u_curve
from context_study.runner import run_batch
from context_study.store import failed_uids, load_results, results_path

# 서버가 컨텍스트 초과로 거절한 문항의 에러 (vLLM 원문 메시지 / LiteLLM 예외 이름).
# Ollama 는 거절하지 않고 조용히 자르므로 num_ctx 를 충분히 줘야 한다 (check_setup 이 확인).
OVERFLOW = ("maximum context length", "ContextWindowExceeded")


# ── 인터페이스 ────────────────────────────────────────────────────────
class Dataset(Protocol):
    name: str       # 결과 그래프 파일 이름에 쓰임 (plot_path 참고)
    plot_kind: str  # 그래프 종류 = 파일 이름 앞부분 (u_curve / pair_heatmap / permutations)
    max_docs: int  # 가장 긴 조건의 문서 수 → check_setup(long_docs=...)

    def build(self, limit: int) -> list[Instance]:
        """실험할 문항 목록. uid 는 결과 캐시 키이므로 형식을 바꾸지 말 것 (CLAUDE.md invariants)."""
        ...

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """(선택) 모델별 판정 표. 없으면 None. 출력은 print_verdicts 가 열 이름을 보고 고른다."""
        ...

    def plot(self, df: pd.DataFrame, out_png: Path) -> None:
        """결과 그래프를 out_png 에 저장."""
        ...


@dataclass(frozen=True)
class ModelRun:
    """실제로 호출할 때 필요한 값 (Model.resolve 결과)."""

    model: str          # LiteLLM 모델명 = 결과 파일 키 (results/litm/<model>.jsonl)
    kw: dict            # call_llm 으로 전달 (api_base, system, num_ctx, think, timeout ...)
    concurrency: int    # 이 모델에 동시에 보낼 요청 수


class Model(Protocol):
    def resolve(self, api: str, offline: bool = False) -> ModelRun:
        """api = Caddy 주소 (예: http://localhost:11435). offline=True 면 서버에 묻지 않고(분석만) 이름을 정한다."""
        ...


# ── 데이터셋 구현 ─────────────────────────────────────────────────────
# 데이터 출처(= uid 접두사) → 정답 위치를 정해 문항을 만드는 함수. 시그니처: (n_docs, gold_pos, limit, seed)
Loader = Callable[..., list[Instance]]


def musique_merged(hops: int) -> Loader:
    """MuSiQue hops-hop, 정답 문단을 하나로 합친 버전의 Loader. 문서 수는 hop 수로 정해진다 (2-hop 19, 3-hop 18)."""

    def load(n_docs: int, gold_pos: int, limit: int | None = None, seed: int = 0) -> list[Instance]:
        expected = musique_n_docs(hops, split=False)
        assert n_docs == expected, f"musique{hops}hop 은 문서 {expected}개 (got n_docs={n_docs})"
        return load_musique_merged_at(hops, gold_pos, limit=limit, seed=seed)

    return load


SOURCES: dict[str, Loader] = {
    "litm": load_with_gold_at,              # 논문 NQ (data/raw/litm)
    "musique2hop": musique_merged(2),       # MuSiQue, hop 문단들을 하나로 합친 것 (data/musique)
    "musique3hop": musique_merged(3),
    # 정답 문단을 나눈 실험은 위치가 여러 개라 UCurve 가 아니라 SplitGold 가 쓴다
}


@dataclass(frozen=True)
class UCurve:
    """closed-book + oracle + n_docs 문서 × 정답 위치 sweep. 모든 조건이 같은 질문 집합(seed)."""

    n_docs: int = 20
    positions: tuple[int, ...] | None = None  # 0-indexed. None = 0..n_docs-1 전부
    seed: int = 0
    source: str = "litm"  # SOURCES 키. uid 접두사도 이것 (litm/..., musique2hop/...)
    plot_kind: ClassVar[str] = "u_curve"

    @property
    def name(self) -> str:
        if self.source == "litm":
            return f"{self.n_docs}docs"  # NQ 는 기존 이름 그대로 (예: 20docs)
        return f"{self.source}_{self.n_docs}docs"

    @property
    def max_docs(self) -> int:
        # check_setup 은 서버 점검용으로 항상 NQ 프롬프트를 보내므로, NQ에 있는 문서 수(10/20/30)여야 한다
        return self.n_docs if self.n_docs in (10, 20, 30) else 20

    def build(self, limit: int) -> list[Instance]:
        load = SOURCES[self.source]
        prefix = self.source
        base = load(self.n_docs, 0, limit=limit, seed=self.seed)  # docs[0]이 정답 문서
        closedbook = [
            replace(i, uid=f"{prefix}/closedbook/{i.condition['q_idx']}", docs=[],
                    condition={**i.condition, "n_docs": 0, "gold_pos": -1, "mode": "closedbook"})
            for i in base
        ]
        oracle = [
            replace(i, uid=f"{prefix}/oracle/{i.condition['q_idx']}", docs=i.docs[:1],
                    condition={**i.condition, "n_docs": 1, "gold_pos": 0, "mode": "oracle"})
            for i in base
        ]
        positions = self.positions if self.positions is not None else range(self.n_docs)
        sweep = [inst for pos in positions for inst in load(self.n_docs, pos, limit=limit, seed=self.seed)]
        instances = closedbook + oracle + sweep
        assert len({i.uid for i in instances}) == len(instances)
        print(f"[{self.name}] closed-book {len(closedbook)} + oracle {len(oracle)} + sweep {len(sweep)} = {len(instances)} / 모델")
        return instances

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """U자 판정: primacy = 처음 - 가운데, recency = 끝 - 가운데, 두 95% CI 하한 > 0 이면 U자."""
        if self.positions == ():
            return None  # 기준선(closed-book, oracle)만 돌린 경우
        return u_shape_test(df, self.n_docs)

    def plot(self, df: pd.DataFrame, out_png: Path) -> None:
        if self.positions == ():
            print("(위치 조건이 없어 그래프 생략)")
            return
        plot_u_curve(df, accuracy_by_position(df), out_png)


# ── 정답 문단을 hop 별로 나눈 실험의 배치 (0-indexed, (hop1, hop2[, hop3])) ──
# 2-hop: 논문 20문서 위치 {1,5,10,15,20} 중 서로 다른 두 자리 20쌍 + 인접 쌍 6개 (합친 문단에 가장 가까운 배치)
GRID = (0, 4, 9, 14, 19)
ADJACENT = ((0, 1), (1, 0), (9, 10), (10, 9), (18, 19), (19, 18))


def two_hop_pairs() -> tuple[tuple[int, ...], ...]:
    pairs = []
    for i in GRID:
        for j in GRID:
            if i != j:
                pairs.append((i, j))
    for pair in ADJACENT:
        pairs.append(pair)
    return tuple(pairs)


# 3-hop: 세 자리 {1, 10, 20} 의 순열 6개 (1-indexed). 자리 집합이 같아서 근거 간 거리와 '가장 안 보이는 근거'는
# 모든 배치에서 같고, 어느 hop 이 어디 있느냐만 다르다 → hop3(답 문서) 위치 3가지 × hop1·hop2 순서 2가지.
# 2-hop 에서는 '답 문서가 끝' 과 '추론 순서대로' 가 늘 같이 움직여서 둘을 가를 수 없었다. 이 설계는 가른다.
THREE_HOP_SLOTS = (0, 9, 19)


# 3-hop: 세 근거를 맨 끝 세 자리 {18, 19, 20} 에 모은 배치. 고르게 놓은 THREE_HOP_SLOTS 와 비교한다.
THREE_HOP_END_SLOTS = (17, 18, 19)


def three_hop_permutations(slots: tuple[int, ...] = THREE_HOP_SLOTS) -> tuple[tuple[int, ...], ...]:
    out = []
    for perm in itertools.permutations(slots):  # 6개
        out.append(perm)
    return tuple(out)


@dataclass(frozen=True)
class SplitGold:
    """MuSiQue hops-hop 의 정답 문단을 원본처럼 hop 별 독립 문서로 두고, 각각 다른 위치에 놓는다 (문서 20 = 정답 hops개 + 방해).

    이름의 split 은 '합친 문단(musique{hops}hop)이 아니라 hop별로 따로'라는 뜻이다 (MuSiQue 원래 형태).

    - 질문은 합친 버전(musique{hops}hop)과 같은 seed·같은 q_idx → 두 실험을 질문끼리 비교 가능.
    - closed-book 은 프롬프트가 같으므로 합친 버전의 uid(musique{hops}hop/closedbook)를 그대로 쓴다.
    - oracle = 정답 문서만 hop1 → hop2 → ..., oracle_rev = 같은 문서를 역순으로 (방해 문서 없이 순서 효과만).
    - placements = () 이면 기준선만 (여유 폭 점검).
    """

    hops: int = 2
    placements: tuple[tuple[int, ...], ...] = ()
    seed: int = 0

    @property
    def plot_kind(self) -> str:
        if self.hops == 2:
            return "pair_heatmap"  # 위치 쌍 히트맵
        return "permutations"      # 세 자리 순열 막대

    @property
    def name(self) -> str:
        return f"musique{self.hops}hop_split_20docs"

    @property
    def max_docs(self) -> int:
        return 20

    def build(self, limit: int) -> list[Instance]:
        prefix = f"musique{self.hops}hop_split"
        forward = tuple(range(self.hops))
        base = load_musique_split_at(self.hops, forward, limit=limit, seed=self.seed)  # docs[:hops] = hop1, hop2, ...
        closedbook = []
        oracle = []
        oracle_rev = []
        for i in base:
            q = i.condition["q_idx"]
            extra = {}
            if "hop_type" in i.condition:
                extra["hop_type"] = i.condition["hop_type"]
            closedbook.append(replace(i, uid=f"musique{self.hops}hop/closedbook/{q}", docs=[],
                                      condition={"n_docs": 0, "gold_pos": -1, "q_idx": q, "mode": "closedbook", **extra}))
            gold_docs = i.docs[:self.hops]
            oracle_cond = {"n_docs": self.hops, "q_idx": q, "mode": "oracle", **extra}
            rev_cond = {"n_docs": self.hops, "q_idx": q, "mode": "oracle_rev", **extra}
            for k in range(self.hops):
                oracle_cond[GOLD_POS_KEYS[k]] = k
                rev_cond[GOLD_POS_KEYS[k]] = self.hops - 1 - k
            oracle.append(replace(i, uid=f"{prefix}/oracle/{q}", docs=gold_docs, condition=oracle_cond))
            oracle_rev.append(replace(i, uid=f"{prefix}/oracle_rev/{q}", docs=list(reversed(gold_docs)), condition=rev_cond))
        sweep = []
        for positions in self.placements:
            sweep.extend(load_musique_split_at(self.hops, positions, limit=limit, seed=self.seed))
        instances = closedbook + oracle + oracle_rev + sweep
        assert len({i.uid for i in instances}) == len(instances)
        print(f"[{self.name}] closed-book {len(closedbook)} + oracle {len(oracle)} + oracle_rev {len(oracle_rev)}"
              f" + 배치 {len(self.placements)}개 {len(sweep)} = {len(instances)} / 모델")
        return instances

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame | None:
        """2-hop: 순서 효과 (order_test). 3-hop: 순열 설계의 짝지은 비교 (permutation_test)."""
        if not self.placements:
            return None
        if self.hops == 2:
            return order_test(df)
        return permutation_test(df)

    def plot(self, df: pd.DataFrame, out_png: Path) -> None:
        if not self.placements:
            print("(배치 조건이 없어 그래프 생략: 조건별 정확도 표를 볼 것)")
            return
        if self.hops == 2:
            pairs = pair_accuracy(df)
            plot_pair_heatmap(df, pairs, hop_position_effect(pairs, GRID), out_png)
            return
        plot_permutations(df, permutation_accuracy(df), out_png)


@dataclass(frozen=True)
class ThreeHopEnd(SplitGold):
    """3-hop 근거를 맨 끝에 모은 배치 6개 + 비교 대상인 고르게 놓은 배치 6개.

    질문: 근거를 고르게 놓아도 남는 컨텍스트 손실이, 맨 끝에 모으면 줄어드는가?
    고르게 놓은 배치와 기준선은 musique3hop_split 과 uid 가 같아서, 이미 돌린 모델은 새 배치 6개만 호출한다.
    """

    hops: int = 3
    placements: tuple[tuple[int, ...], ...] = three_hop_permutations(THREE_HOP_END_SLOTS) + three_hop_permutations()

    @property
    def plot_kind(self) -> str:
        return "end_cluster"

    @property
    def name(self) -> str:
        return "musique3hop_end_20docs"

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame | None:
        return end_cluster_test(df, THREE_HOP_END_SLOTS)

    def plot(self, df: pd.DataFrame, out_png: Path) -> None:
        plot_end_cluster(df, THREE_HOP_END_SLOTS, out_png)


# ── 모델 구현 ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Ollama:
    """Ollama (GPU별 컨테이너, Caddy 경로로 구분). ollama_chat/ 접두사여야 chat 템플릿과 think 가 적용됨."""

    model: str                  # 예: "qwen3:8b"
    route: str                  # Caddy 경로, 예: "/g6"
    num_ctx: int = 8192         # 안 늘리면 긴 프롬프트가 조용히 잘림
    think: bool | None = None   # qwen3 는 False (안 끄면 100토큰을 전부 thinking 에 써서 빈 답)
    concurrency: int = 4        # = 서버 OLLAMA_NUM_PARALLEL

    def resolve(self, api: str, offline: bool = False) -> ModelRun:
        kw: dict = {"api_base": api + self.route, "num_ctx": self.num_ctx}
        if self.think is not None:
            kw["think"] = self.think
        return ModelRun(f"ollama_chat/{self.model}", kw, self.concurrency)


@dataclass(frozen=True)
class Vllm:
    """vLLM (OpenAI 호환). 모델 이름은 서버 /v1/models 에서 읽음 → 가중치 출처(미러/공식)마다 결과 파일이 따로."""

    route: str                       # Caddy 경로, 예: "/llama2/v1"
    offline_id: str                  # 서버에 못 물을 때(분석만) 쓸 HF 모델 ID
    system: str | None = None        # system 메시지 (Llama-2 chat: 논문 기본 시스템 프롬프트)
    concurrency: int = 30            # 초과분은 vLLM 대기열에서 기다림
    timeout: float = 300             # 대기열 시간 포함
    extra_body: dict | None = None   # 요청 본문에 그대로 붙일 값. Qwen3: {"chat_template_kwargs": {"enable_thinking": False}}

    def resolve(self, api: str, offline: bool = False) -> ModelRun:
        base = api + self.route
        served = self.offline_id
        if not offline:
            with urllib.request.urlopen(f"{base}/models", timeout=10) as r:
                served = json.load(r)["data"][0]["id"]
        kw: dict = {"api_base": base, "timeout": self.timeout}
        if self.system:
            kw["system"] = self.system
        if self.extra_body:
            kw["extra_body"] = self.extra_body  # LiteLLM 이 OpenAI 요청 본문에 합쳐 보냄
        return ModelRun(f"hosted_vllm/{served}", kw, self.concurrency)


# ── 공통 실행·분석 ────────────────────────────────────────────────────
def overflow_uids(model: str, want: set[str]) -> set[str]:
    """서버가 컨텍스트 초과로 거절한(그리고 한 번도 성공 못 한) uid."""
    return {u for u, e in failed_uids(results_path(model)).items() if u in want and any(k in e for k in OVERFLOW)}


async def run(dataset: Dataset, runs: list[ModelRun], instances: list[Instance]) -> None:
    print("\n== 서버 점검")
    await asyncio.gather(*(check_setup(r.model, long_docs=dataset.max_docs, **r.kw) for r in runs))
    print("\n== 실행 (모델 동시, 중단해도 다시 실행하면 남은 것만)")
    jobs = []
    for k, r in enumerate(runs):
        over = overflow_uids(r.model, {i.uid for i in instances})  # 매번 거절되므로 다시 보내지 않음
        todo = [i for i in instances if i.uid not in over]
        if over:
            print(f"  {r.model}: 컨텍스트 초과로 건너뜀 {len(over)}")
        # position=k: 모델마다 진행 막대를 다른 줄에
        jobs.append(run_batch(todo, r.model, concurrency=r.concurrency, position=k, **r.kw))
    await asyncio.gather(*jobs)
    print("\n" * len(runs))


def load(runs: list[ModelRun], instances: list[Instance]) -> tuple[pd.DataFrame, list[str]]:
    """결과를 읽어 이 실험의 문항만 남기고, 완료 점검을 출력한다. → (df, 다 끝난 모델 목록)

    컨텍스트 초과로 거절된 질문은 그 모델에서 모든 조건을 제외 (논문의 Llama-2 처리와 같음: 4096 초과 skip).
    """
    paths = [results_path(r.model) for r in runs if results_path(r.model).exists()]
    if not paths:
        print("결과 파일 없음:", [results_path(r.model).name for r in runs])
        return pd.DataFrame(), []
    want = {i.uid for i in instances}
    q_of = {i.uid: i.condition["q_idx"] for i in instances}
    df = load_results(paths)
    df = df[df["uid"].isin(want)]

    done, drop = [], pd.Series(False, index=df.index)
    print("\n== 완료 점검")
    for r in runs:
        got = set(df.loc[df["model"] == r.model, "uid"])
        over = overflow_uids(r.model, want)
        missing = want - got - over
        if not missing:
            done.append(r.model)
        line = f"  {r.model}: 성공 {len(got)}" + (f" + 컨텍스트 초과 {len(over)}" if over else "") + f" / {len(want)}"
        print(line + ("" if not missing else f"  ← 미완료 {len(missing)}: 다시 실행하면 남은 것만"))
        if over:
            over_q = {q_of[u] for u in over}
            print(f"    → 질문 {len(over_q)}개를 이 모델의 모든 조건에서 제외")
            drop |= (df["model"] == r.model) & df["cond_q_idx"].isin(over_q)
    return df[~drop], done


def print_verdicts(verdicts: pd.DataFrame) -> None:
    """Dataset.analyze 결과를 한 줄씩 판정으로. UCurve(u_shape_test) / SplitGold(order_test) 를 열 이름으로 구분."""
    if "contrast" in verdicts:
        names = {"answer_at_end": "hop3(답 문서)가 맨 뒤 - 아닐 때",
                 "hop1_first": "hop1이 hop2 앞 - 뒤",
                 "forward_vs_rev": "완전 정방향 - 완전 역방향",
                 "end_vs_even": "맨 끝에 모음 - 고르게 놓음",
                 "end_vs_even_ans20": "맨 끝에 모음 - 고르게 놓음 (둘 다 답 문서 20번)",
                 "loss_even": "손실: oracle - 고르게 놓음",
                 "loss_end": "손실: oracle - 맨 끝에 모음"}
        print("== 3-hop 배치 비교  (질문끼리 짝지은 차이 [95% CI], 0을 안 포함하면 유의)")
        for r in verdicts.itertuples():
            mark = "유의" if r.lo > 0 or r.hi < 0 else "-"
            print(f"  {r.model} [{r.hop_setting}, 질문 {r.n_q}개]  {names[r.contrast]}: "
                  f"{r.effect:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  {mark}")
        return
    if "effect" in verdicts:
        print("== 순서 효과  (hop1→hop2 배치 - hop2→hop1 배치, 같은 두 자리끼리, [95% CI])")
        for r in verdicts.itertuples():
            if r.lo > 0:
                v = "hop1이 앞일 때 유리"
            elif r.hi < 0:
                v = "hop2가 앞일 때 유리"
            else:
                v = "순서 효과 없음"
            print(f"  {r.model} (질문 {r.n_q}개, 자리 쌍 {r.n_pairs}개)  {r.effect:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  ⇒ {v}")
        return
    print("== 판정  (primacy = 처음 - 가운데, recency = 끝 - 가운데, [95% CI], 두 하한 > 0 이면 U자)")
    for r in verdicts.itertuples():
        v = "U자 재현" if r.u_shape else ("primacy만" if r.primacy_lo > 0 else "recency만" if r.recency_lo > 0 else "U자 아님")
        print(f"  {r.model} (질문 {r.n_q}개)  처음 {r.acc_first:.2f} | 가운데({r.middle}) {r.acc_middle:.2f} | 끝 {r.acc_last:.2f}"
              f"  → primacy {r.primacy:+.2f} [{r.primacy_lo:+.2f}, {r.primacy_hi:+.2f}],"
              f" recency {r.recency:+.2f} [{r.recency_lo:+.2f}, {r.recency_hi:+.2f}]  ⇒ {v}")


def plot_path(dataset: Dataset, runs: list[ModelRun], instances: list[Instance]) -> Path:
    """그래프 파일 경로. 종류·데이터셋·질문 수·모델이 이름에 다 들어가서 실행 조건이 다르면 덮어쓰지 않는다.

    예: results/litm/plots/u_curve_musique2hop_19docs_q1250_hosted_vllm_meta-llama_Llama-2-13b-chat-hf.png
    질문 수는 요청한 수 (컨텍스트 초과로 빠진 질문은 그래프 제목이 아니라 완료 점검 출력에 나온다).
    """
    q_ids = set()
    for inst in instances:
        q_ids.add(inst.condition["q_idx"])
    model_names = []
    for r in runs:
        model_names.append(results_path(r.model).stem)  # 결과 파일 이름과 같은 표기
    models = "+".join(model_names)
    return RESULTS_DIR / "plots" / f"{dataset.plot_kind}_{dataset.name}_q{len(q_ids)}_{models}.png"


def analyze(dataset: Dataset, runs: list[ModelRun], instances: list[Instance]) -> bool:
    """완료 점검 → 조건별 정확도 → 그래프 → 판정(다 끝난 모델만) → 요약 JSON. 모두 끝났으면 True."""
    df, done = load(runs, instances)
    if df.empty:
        return False

    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", 100):
        print("\n== 조건별 정확도")
        print(accuracy_table(df).round(3))
    dataset.plot(df, plot_path(dataset, runs, instances))

    if not done:
        print("\n(다 끝난 모델이 없어 판정은 건너뜀)")
        return False
    verdicts = dataset.analyze(df[df["model"].isin(done)])
    if verdicts is not None and not verdicts.empty:
        print()
        print_verdicts(verdicts)
    else:
        print("\n(이 데이터셋 설정에는 판정 검정이 없음)")
    export_summary()
    return len(done) == len(runs)


def main(datasets: dict[str, Dataset], models: dict[str, Model], default_models: list[str],
         default_dataset: str | None = None, argv: list[str] | None = None) -> int:
    """공통 CLI. datasets/models = 이름 → 구현 (run.py 의 레지스트리)."""
    ap = argparse.ArgumentParser(description="Lost in the Middle 실험 (데이터셋·모델 선택)")
    ap.add_argument("--dataset", choices=list(datasets), default=default_dataset or next(iter(datasets)))
    ap.add_argument("--models", nargs="+", choices=list(models), default=default_models, help="실행할 모델 (여러 개 가능)")
    ap.add_argument("--api", default=os.getenv("LAB_API", "http://localhost:11435"),
                    help="Caddy 주소. 내 PC(터널): http://localhost:11435 (기본), 서버에서 직접: http://localhost:22222")
    ap.add_argument("--limit", type=int, default=100, help="조건당 문항 수 (기본 100, 전체 2655)")
    ap.add_argument("--concurrency", type=int, default=None, help="모든 모델의 동시 요청 수를 이 값으로 (기본: 모델별 설정)")
    ap.add_argument("--analyze-only", action="store_true", help="모델 호출 없이 쌓인 결과로 분석만")
    args = ap.parse_args(argv)

    load_dotenv(EXPERIMENTS_DIR / ".env")
    dataset = datasets[args.dataset]
    try:
        runs = [models[m].resolve(args.api, offline=args.analyze_only) for m in args.models]
    except OSError as e:
        print(f"서버 연결 실패 ({args.api}): {e}\n터널/서버 상태 확인, 또는 --analyze-only")
        return 1
    if args.concurrency:
        runs = [replace(r, concurrency=args.concurrency) for r in runs]
    for r in runs:
        print(f"모델: {r.model}  (동시 {r.concurrency}) → {results_path(r.model).name}")

    instances = dataset.build(args.limit)
    if not args.analyze_only:
        asyncio.run(run(dataset, runs, instances))
    return 0 if analyze(dataset, runs, instances) else 1
