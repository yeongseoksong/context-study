"""논문 초안(doc/paper_draft.md)의 그림 1~6 을 matplotlib 으로 그린다. 글자는 모두 영어.

그림 1~3  정답 문서 1개: 위치별 정답률 곡선. (a) NQ-Open, (b) MuSiQue 2-hop 합친 문서
그림 4    2-hop 두 근거의 배치별 정답률 히트맵, 네 모델
그림 5    3-hop(체인형) Llama-2 의 여섯 배치별 정답률
그림 6    3-hop(체인형) 답 문서의 위치별 정답률, 네 모델 비교

곡선·막대의 오차막대는 95% 신뢰구간이다.

실행 (experiments/ 에서): uv run python scripts/plot_paper.py
모델 호출은 없다. 저장된 결과만 읽는다.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from context_study.paths import RESULTS_DIR
from context_study.store import load_results

MODEL_FILES: dict[str, str] = {
    "Llama-2": "hosted_vllm_meta-llama_Llama-2-13b-chat-hf",
    "Llama-3.1": "hosted_vllm_meta-llama_Llama-3.1-8B-Instruct",
    "Qwen2.5": "hosted_vllm_Qwen_Qwen2.5-7B-Instruct",
    "Qwen3": "hosted_vllm_Qwen_Qwen3-8B",
}
N_THREE_HOP_PLACEMENTS = 6
N_TWO_HOP_PLACEMENTS = 26
POSITIONS = [1, 10, 20]  # 프롬프트의 Document [k] 번호 (1부터 셈)
PLOT_DIR = RESULTS_DIR / "plots"
PAGE_WIDTH = 5.5  # 인치. NeurIPS 본문 폭. 실제 크기로 그려야 글자 크기가 본문과 맞는다

# 답 문서의 위치는 순서가 있는 값이므로 한 색의 밝기로 구분한다 (흑백 인쇄에서도 구분됨)
POSITION_COLORS: dict[int, str] = {1: "#dbe7f3", 10: "#8fb3d6", 20: "#2f6299"}
# 모델은 색과 표식 모양을 함께 써서 구분한다
MODEL_STYLES: dict[str, dict[str, str]] = {
    "Llama-2": {"color": "#2f6299", "marker": "o"},
    "Llama-3.1": {"color": "#d1661f", "marker": "s"},
    "Qwen2.5": {"color": "#2f8f5b", "marker": "^"},
    "Qwen3": {"color": "#7d4fa3", "marker": "D"},
}
EDGE = "black"
EDGE_WIDTH = 0.6
ERROR_STYLE = {"elinewidth": 0.8, "capthick": 0.8}


def keep_complete_questions(sweep: pd.DataFrame, n_conditions: int) -> pd.DataFrame:
    """모든 배치에 답한 문항만 남긴다 (컨텍스트 초과로 거절된 문항은 모든 배치에서 제외)."""
    n_answers = sweep.groupby("cond_q_idx")["uid"].count()
    complete_questions = n_answers[n_answers == n_conditions].index
    return sweep[sweep["cond_q_idx"].isin(complete_questions)].copy()


def select_three_hop(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """한 모델의 (여섯 배치에 모두 답한 문항의 결과, 같은 문항의 oracle 정답률 %)."""
    df = df[df["uid"].str.startswith("musique3hop_split/")]
    df = df[df["cond_hop_type"] == "3hop1"]  # 논문은 체인형(앞 단계의 답이 다음 단계로 이어지는 질문)만 다룬다
    is_sweep = df["cond_mode"].isna()  # 비어 있으면 위치를 바꾼 문항, 값이 있으면 oracle
    sweep = df[is_sweep]
    # 1·10·20번에 고르게 놓은 배치만 사용 (맨 끝에 모은 배치 musique3hop_end 는 제외)
    even_slots = [position - 1 for position in POSITIONS]
    in_even_slots = sweep[["cond_gold_pos", "cond_gold_pos2", "cond_gold_pos3"]].isin(even_slots).all(axis=1)
    sweep = sweep[in_even_slots]
    oracle = df[df["cond_mode"] == "oracle"]

    sweep = keep_complete_questions(sweep, N_THREE_HOP_PLACEMENTS)
    oracle = oracle[oracle["cond_q_idx"].isin(sweep["cond_q_idx"])]

    # 저장된 위치는 0부터 세므로 1을 더한다
    sweep["hop1"] = sweep["cond_gold_pos"].astype(int) + 1
    sweep["hop2"] = sweep["cond_gold_pos2"].astype(int) + 1
    sweep["hop3"] = sweep["cond_gold_pos3"].astype(int) + 1
    return sweep, float(oracle["correct"].mean()) * 100


def mean_and_ci(rows: pd.DataFrame) -> tuple[float, float]:
    """(평균 정답률 %, 95% 신뢰구간의 반폭 %). 질문마다 먼저 평균을 내고 질문 사이의 표준오차를 쓴다."""
    by_question = rows.groupby("cond_q_idx")["correct"].mean()
    standard_error = by_question.std(ddof=1) / np.sqrt(len(by_question))
    return float(by_question.mean()) * 100, float(1.96 * standard_error) * 100


def draw_bar(ax: plt.Axes, x: float, rows: pd.DataFrame, width: float, color: str) -> None:
    value, half_width = mean_and_ci(rows)
    ax.bar(x, value, width=width, color=color, edgecolor=EDGE, linewidth=EDGE_WIDTH,
           yerr=half_width, capsize=2, error_kw=ERROR_STYLE)


def draw_placements(ax: plt.Axes, sweep: pd.DataFrame, oracle: float) -> None:
    """그림 5: Llama-2 의 여섯 배치. 막대 아래에 1·10·20번 자리에 놓인 문서를 위에서부터 적는다."""
    # (hop1, hop2, hop3) 의 위치. 답 문서(hop3)의 위치가 같은 것끼리 붙여 놓는다
    placements = [(10, 20, 1), (20, 10, 1), (1, 20, 10), (20, 1, 10), (1, 10, 20), (10, 1, 20)]
    centers = [0.0, 0.8, 2.0, 2.8, 4.0, 4.8]
    for x, (hop1, hop2, hop3) in zip(centers, placements):
        is_placement = (sweep["hop1"] == hop1) & (sweep["hop2"] == hop2) & (sweep["hop3"] == hop3)
        draw_bar(ax, x, sweep[is_placement], 0.8, POSITION_COLORS[hop3])
        document_at = {hop1: "B1", hop2: "B2", hop3: "A"}
        for row, position in enumerate(POSITIONS):
            weight = "normal"
            if position == hop3:
                weight = "bold"
            ax.annotate(document_at[position], (x, 0), xytext=(0, -9 - 10 * row), textcoords="offset points",
                        ha="center", va="center", fontsize=8, fontweight=weight, annotation_clip=False)
    for row, position in enumerate(POSITIONS):  # 줄 이름
        ax.annotate(f"Pos. {position}", (-0.6, 0), xytext=(-3, -9 - 10 * row), textcoords="offset points",
                    ha="right", va="center", fontsize=8, annotation_clip=False)
    ax.axhline(oracle, color="black", linewidth=0.9, linestyle="--")
    ax.set_xlim(-0.6, 5.4)
    ax.set_xticks([])
    ax.set_xlabel("Evidence placement (A: answer, B1/B2: bridge documents)", labelpad=36)
    ax.set_ylabel("Accuracy (%)")


def draw_models(ax: plt.Axes, sweeps: dict[str, pd.DataFrame], oracles: dict[str, float]) -> None:
    """그림 6: x = 모델, 막대 = 답 문서의 위치 (다리 문서의 순서가 다른 두 배치의 평균)."""
    width = 0.26
    for group, (model, sweep) in enumerate(sweeps.items()):
        for k, position in enumerate(POSITIONS):
            rows = sweep[sweep["hop3"] == position]
            draw_bar(ax, group + (k - 1) * width, rows, width, POSITION_COLORS[position])
        ax.hlines(oracles[model], group - 0.43, group + 0.43, color="black", linewidth=0.9, linestyle="--")
    ax.set_xlim(-0.55, len(sweeps) - 0.45)
    ax.set_xticks(range(len(sweeps)), list(sweeps.keys()))
    ax.set_ylabel("Accuracy (%)")


def style_axes(ax: plt.Axes) -> None:
    """축과 격자의 공통 모양."""
    ax.set_axisbelow(True)  # 격자를 데이터 뒤로
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, name: str) -> None:
    path = PLOT_DIR / f"{name}.png"
    fig.savefig(path, dpi=400)
    plt.close(fig)
    print("저장:", path)


def draw_curve(ax: plt.Axes, df: pd.DataFrame, source: str, n_docs: int, model: str, with_baselines: bool) -> None:
    """한 모델의 위치별 정답률 곡선. source = uid 의 앞부분 (litm = NQ, musique2hop = 2-hop 합친 문서)."""
    color = MODEL_STYLES[model]["color"]
    sweep = df[df["uid"].str.startswith(f"{source}/n{n_docs}_g")]
    sweep = keep_complete_questions(sweep, n_docs)
    positions = []
    values = []
    half_widths = []
    for position, rows in sweep.groupby("cond_gold_pos"):
        value, half_width = mean_and_ci(rows)
        positions.append(int(position) + 1)  # 저장된 위치는 0부터 센다
        values.append(value)
        half_widths.append(half_width)
    ax.errorbar(positions, values, yerr=half_widths, color=color, marker=MODEL_STYLES[model]["marker"],
                markersize=3, linewidth=1.1, elinewidth=0.6, capsize=1.5, capthick=0.6, label=model)
    print(f"  {source} {model}: 문항 {sweep['cond_q_idx'].nunique()}, 맨 앞 {values[0]:.1f}, 맨 끝 {values[-1]:.1f}")

    if with_baselines:
        for mode, line_style in (("oracle", "--"), ("closedbook", ":")):
            baseline = df[df["uid"].str.startswith(f"{source}/{mode}/")]
            baseline = baseline[baseline["cond_q_idx"].isin(sweep["cond_q_idx"])]
            ax.axhline(float(baseline["correct"].mean()) * 100, color=color, linewidth=0.9, linestyle=line_style)


def plot_curves(results: dict[str, pd.DataFrame], models: list[str], with_baselines: bool, name: str) -> None:
    """그림 1~3: 왼쪽 NQ, 오른쪽 2-hop 합친 문서."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.6), sharey=True, layout="constrained")
    panels = [
        (axes[0], "litm", 20, "(a) NQ-Open"),
        (axes[1], "musique2hop", 19, "(b) MuSiQue 2-hop (merged)"),
    ]
    for ax, source, n_docs, caption in panels:
        for model in models:
            draw_curve(ax, results[model], source, n_docs, model, with_baselines)
        ax.set_xticks([1, 5, 10, 15, n_docs])
        ax.set_xlabel(f"Position of answer document\n{caption}", linespacing=1.7)
        ax.set_ylim(0, 100)
        style_axes(ax)
    axes[0].set_ylabel("Accuracy (%)")

    handles = []
    for model in models:
        handles.append(plt.Line2D([], [], linewidth=1.1, markersize=3, label=model, **MODEL_STYLES[model]))  # ** = 객체 펼치기
    if with_baselines:
        handles.append(plt.Line2D([], [], color="black", linewidth=0.9, linestyle="--", label="Oracle"))
        handles.append(plt.Line2D([], [], color="black", linewidth=0.9, linestyle=":", label="Closed-book"))
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    save(fig, name)


def plot_heatmaps(results: dict[str, pd.DataFrame], name: str) -> None:
    """그림 4: 다리 문서(행) × 답 문서(열) 위치별 정답률. 색 범위는 모델마다 따로 잡는다."""
    fig, axes = plt.subplots(2, 2, figsize=(PAGE_WIDTH, 5.4), layout="constrained")
    letters = ["a", "b", "c", "d"]
    for k, (model, df) in enumerate(results.items()):
        ax = axes[k // 2][k % 2]  # 2행 2열에 차례로
        sweep = df[df["uid"].str.startswith("musique2hop_split/n20_g")]
        sweep = keep_complete_questions(sweep, N_TWO_HOP_PLACEMENTS)
        table = sweep.pivot_table(index="cond_gold_pos", columns="cond_gold_pos2", values="correct") * 100
        values = table.to_numpy()
        lowest = np.nanmin(values)
        highest = np.nanmax(values)
        ax.set_facecolor("#f2f2f2")  # 실험하지 않은 배치는 회색
        ax.imshow(values, cmap="Blues", vmin=lowest - 4, vmax=highest + 4)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                if np.isnan(value):
                    continue
                ink = "black"
                if value > (lowest + highest) / 2 + 1:
                    ink = "white"
                ax.text(column, row, f"{value:.1f}", ha="center", va="center", color=ink, fontsize=6.5)
        ax.set_xticks(range(values.shape[1]), [str(int(c) + 1) for c in table.columns])
        ax.set_yticks(range(values.shape[0]), [str(int(r) + 1) for r in table.index])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_linewidth(0.6)
        ax.set_xlabel(f"Position of answer document\n({letters[k]}) {model}", linespacing=1.7)
        if k % 2 == 0:
            ax.set_ylabel("Position of bridge document")
        print(f"  2-hop {model}: 문항 {sweep['cond_q_idx'].nunique()}, {lowest:.1f}~{highest:.1f}")
    save(fig, name)


def finish_three_hop(fig: plt.Figure, ax: plt.Axes, name: str) -> None:
    """그림 5·6 공통: 축 모양, 범례(막대 색 = 답 문서의 위치), 저장."""
    ax.set_ylim(0, 100)
    style_axes(ax)
    ax.tick_params(axis="x", length=0)
    handles = []
    for position in POSITIONS:
        handles.append(Patch(facecolor=POSITION_COLORS[position], edgecolor=EDGE, linewidth=EDGE_WIDTH,
                             label=f"Answer at {position}"))
    handles.append(plt.Line2D([], [], color="black", linewidth=0.9, linestyle="--", label="Oracle"))
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    save(fig, name)


def plot_three_hop(results: dict[str, pd.DataFrame], llama2_name: str, models_name: str) -> None:
    """그림 5 (Llama-2 의 여섯 배치)와 그림 6 (네 모델 비교)."""
    sweeps: dict[str, pd.DataFrame] = {}
    oracles: dict[str, float] = {}
    for model, df in results.items():
        sweeps[model], oracles[model] = select_three_hop(df)
        print(f"  3-hop {model}: 문항 {sweeps[model]['cond_q_idx'].nunique()}, oracle {oracles[model]:.1f}")

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 2.5), layout="constrained")
    draw_placements(ax, sweeps["Llama-2"], oracles["Llama-2"])
    finish_three_hop(fig, ax, llama2_name)

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 2.3), layout="constrained")
    draw_models(ax, sweeps, oracles)
    finish_three_hop(fig, ax, models_name)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.columnspacing": 1.0,
        "legend.handlelength": 1.4,
    })
    results: dict[str, pd.DataFrame] = {}
    for model, file_name in MODEL_FILES.items():
        results[model] = load_results([RESULTS_DIR / f"{file_name}.jsonl"])

    plot_curves(results, ["Llama-2"], True, "paper_fig1_llama2")
    plot_curves(results, ["Llama-2", "Llama-3.1"], True, "paper_fig2_llama2_llama31")
    plot_curves(results, list(MODEL_FILES), False, "paper_fig3_four_models")
    plot_heatmaps(results, "paper_fig4_2hop_heatmaps")
    plot_three_hop(results, "paper_fig5_3hop_llama2", "paper_fig6_3hop_models")


if __name__ == "__main__":
    main()
