"""[결과 계층] 출력물: U자 곡선 그래프(논문 Figure 5 형식), 리뷰 웹페이지용 요약 JSON."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .analysis import accuracy_summary_rows
from .paths import SUMMARY_PATH
from .store import load_all_results


def plot_u_curve(df: pd.DataFrame, summary: pd.DataFrame, out_png: Path | None = None) -> plt.Figure:
    """정답 위치(x) vs 정확도(y) 그래프. 문서 수마다 패널 하나, 모델마다 선 하나.

    오차막대 = 95% CI, 점선 = closed-book(문서 없이), 파선 = oracle(정답 문서만). 색은 모델별로 같다.
    df 는 store.load_results() 결과, summary 는 analysis.accuracy_by_position(df) 결과.
    """
    refs = df[df["cond_mode"].notna()].groupby(["model", "cond_mode"])["correct"].mean()  # 기준선 값
    n_values = sorted(summary["cond_n_docs"].unique())
    fig, axes = plt.subplots(1, len(n_values), figsize=(5 * len(n_values), 4), squeeze=False, sharey=True)
    for ax, n in zip(axes[0], n_values):
        sub = summary[summary["cond_n_docs"] == n]
        for model, s in sub.groupby("model"):
            line = ax.errorbar(s["cond_gold_pos"] + 1, s["acc"], yerr=s["ci95"], marker="o", capsize=3, label=model)
            color = line[0].get_color()
            for mode, style in (("closedbook", ":"), ("oracle", "--")):
                if (model, mode) in refs:
                    ax.axhline(refs[(model, mode)], ls=style, color=color, alpha=0.6, lw=1)
        ax.set_title(f"{n} total retrieved documents")
        ax.set_xlabel("Position of document with the answer (1-indexed)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Accuracy (best subspan EM)")
    axes[0][-1].legend(fontsize=8, title="dashed=oracle, dotted=closed-book", title_fontsize=7)
    fig.tight_layout()
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150)
        print(f"plot -> {out_png}")
    return fig


def plot_pair_heatmap(df: pd.DataFrame, pairs: pd.DataFrame, marginals: pd.DataFrame | None = None,
                      out_png: Path | None = None) -> plt.Figure:
    """정답 문서 2개 실험: hop1 위치(행) × hop2 위치(열) 정확도 히트맵 + 가장자리 평균. 모델마다 패널 하나.

    - 칸 숫자 = 그 배치의 정확도. 색 범위 = 배치 정확도의 최소~최대. 위치는 1-indexed.
    - 오른쪽 띠 = 행 평균 (hop1 을 그 자리에 고정, 격자 위 나머지 칸 평균),
      아래 띠 = 열 평균 (hop2 를 그 자리에 고정). 인접 쌍처럼 격자 밖인 행·열은 비워 둔다.
    - 제목에 closed-book / oracle / 역순 oracle 기준선.
    df = store.load_results() 결과, pairs = analysis.pair_accuracy(df), marginals = analysis.hop_position_effect(pairs, grid).
    """
    refs = df[df["cond_mode"].notna()].groupby(["model", "cond_mode"])["correct"].mean()
    models = sorted(pairs["model"].unique())
    fig = plt.figure(figsize=(7 * len(models), 6.2))
    panels = fig.subfigures(1, len(models), squeeze=False)[0]
    for panel, model in zip(panels, models):
        sub = pairs[pairs["model"] == model]
        grid = sub.pivot(index="cond_gold_pos", columns="cond_gold_pos2", values="acc")
        vmin, vmax = sub["acc"].min(), sub["acc"].max()  # 0~1 로 두면 배치 간 차이가 안 보인다
        middle = (vmin + vmax) / 2
        axes = panel.subplots(2, 2, gridspec_kw={"width_ratios": [len(grid.columns), 1],
                                                 "height_ratios": [len(grid.index), 1], "wspace": 0.05, "hspace": 0.05})
        ax, right, bottom, corner = axes[0][0], axes[0][1], axes[1][0], axes[1][1]
        corner.axis("off")

        image = ax.imshow(grid.to_numpy(), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        _annotate(ax, grid.to_numpy(), middle)
        ax.set_xticks([])
        ax.set_yticks(range(len(grid.index)), [str(int(r) + 1) for r in grid.index])
        ax.set_ylabel("Position of hop-1 (bridge) document")

        # 가장자리 평균: 격자 밖 행·열은 NaN (빈칸)
        row_means = pd.Series(float("nan"), index=grid.index)
        col_means = pd.Series(float("nan"), index=grid.columns)
        if marginals is not None:
            m = marginals[marginals["model"] == model]
            for r in m.itertuples():
                if r.hop.startswith("hop1"):
                    row_means[r.position] = r.acc
                else:
                    col_means[r.position] = r.acc
        right_values = row_means.to_numpy().reshape(-1, 1)
        bottom_values = col_means.to_numpy().reshape(1, -1)
        right.imshow(right_values, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        bottom.imshow(bottom_values, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        _annotate(right, right_values, middle)
        _annotate(bottom, bottom_values, middle)
        right.set_xticks([0], ["row\nmean"], fontsize=7)
        right.xaxis.tick_top()
        right.set_yticks([])
        bottom.set_yticks([0], ["col mean"], fontsize=7)
        bottom.set_xticks(range(len(grid.columns)), [str(int(c) + 1) for c in grid.columns])
        bottom.set_xlabel("Position of hop-2 (answer) document")

        cb = refs.get((model, "closedbook"), float("nan"))
        oracle = refs.get((model, "oracle"), float("nan"))
        oracle_rev = refs.get((model, "oracle_rev"), float("nan"))
        panel.suptitle(f"{model}\nclosed-book {cb:.2f} | oracle(2 docs) {oracle:.2f} | reversed {oracle_rev:.2f}",
                       fontsize=8)
        # 모든 칸(본 히트맵·가장자리 띠)에서 같은 폭을 빼야 아래 띠가 본 히트맵과 열이 맞는다
        panel.colorbar(image, ax=[ax, right, bottom, corner], label="Accuracy (best subspan EM)", shrink=0.8)
    _save(fig, out_png)
    return fig


def _annotate(ax: plt.Axes, values, middle: float) -> None:
    """히트맵 칸마다 값을 적는다 (빈칸은 건너뜀). 밝은 칸은 검은 글씨, 어두운 칸은 흰 글씨."""
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            value = values[y, x]
            if pd.notna(value):
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color="black" if value > middle else "white")


def plot_baselines(baselines: pd.DataFrame, out_png: Path | None = None) -> plt.Figure:
    """MuSiQue 기준선 막대그래프: hop 설정(x 묶음) × 조건(막대). 오차막대 = 95% CI.

    baselines = analysis.baseline_accuracy() 결과. 모델이 여럿이면 모델마다 패널 하나.
    """
    conditions = ["closed-book", "oracle: merged 1 doc", "oracle: separate docs, hop order", "oracle: separate docs, reversed"]
    settings = ["2-hop", "3hop1", "3hop2"]
    models = sorted(baselines["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(8 * len(models), 4.5), squeeze=False)
    width = 0.2
    for ax, model in zip(axes[0], models):
        sub = baselines[baselines["model"] == model].set_index(["hop_setting", "condition"])
        for k, cond in enumerate(conditions):
            xs, ys, errs = [], [], []
            for i, setting in enumerate(settings):
                if (setting, cond) in sub.index:
                    xs.append(i + (k - 1.5) * width)
                    ys.append(sub.loc[(setting, cond), "acc"])
                    errs.append(sub.loc[(setting, cond), "ci95"])
            bars = ax.bar(xs, ys, width, yerr=errs, capsize=2, label=cond)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        labels = []
        for setting in settings:
            n = sub.loc[setting, "n"].max() if setting in sub.index.get_level_values(0) else 0
            labels.append(f"{setting}\n(n={n})")
        ax.set_xticks(range(len(settings)), labels)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy (best subspan EM)")
        ax.set_title(f"MuSiQue baselines (no distractors)\n{model}", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out_png)
    return fig


def plot_permutations(df: pd.DataFrame, perm: pd.DataFrame, out_png: Path | None = None) -> plt.Figure:
    """3-hop 세 자리 순열: x = hop3(답 문서) 위치, 막대 = hop1 이 hop2 보다 앞 / 뒤. 패널 = 전체 / 3hop1 / 3hop2.

    가로선 = 같은 질문 유형의 oracle(정방향, 실선) / oracle_rev(점선) / closed-book(점). 오차막대 = 95% CI.
    df 는 결과 전체(기준선 포함), perm 은 analysis.permutation_accuracy() 결과. 모델이 여럿이면 모델마다 한 줄.
    """
    settings = ["all", "3hop1", "3hop2"]
    models = sorted(perm["model"].unique())
    fig, axes = plt.subplots(len(models), len(settings), figsize=(5 * len(settings), 4.2 * len(models)),
                             squeeze=False, sharey=True)
    base = df[df["cond_mode"].notna()]
    width = 0.35
    for row, model in enumerate(models):
        for ax, setting in zip(axes[row], settings):
            sub = perm[(perm["model"] == model) & (perm["hop_setting"] == setting)]
            positions = sorted(sub["hop3_pos"].unique())
            for k, (first, label) in enumerate(((True, "hop1 before hop2"), (False, "hop2 before hop1"))):
                part = sub[sub["hop1_first"] == first].set_index("hop3_pos").reindex(positions)
                xs = [i + (k - 0.5) * width for i in range(len(positions))]
                bars = ax.bar(xs, part["acc"], width, yerr=part["ci95"], capsize=2, label=label)
                ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
            refs = base[base["model"] == model]
            if setting != "all":
                refs = refs[refs["cond_hop_type"] == setting]
            for mode, style in (("oracle", "-"), ("oracle_rev", "--"), ("closedbook", ":")):
                values = refs.loc[refs["cond_mode"] == mode, "correct"]
                if len(values):
                    ax.axhline(values.mean(), ls=style, color="gray", lw=1, label=f"{mode} {values.mean():.2f}")
            n_q = int(sub["n"].max()) if len(sub) else 0
            ax.set_xticks(range(len(positions)), [str(int(p) + 1) for p in positions])
            ax.set_xlabel("Position of hop-3 (answer) document (1-indexed)")
            ax.set_title(f"{setting} (n={n_q})\n{model}", fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=6, loc="upper left")
        axes[row][0].set_ylabel("Accuracy (best subspan EM)")
    fig.tight_layout()
    _save(fig, out_png)
    return fig


def plot_end_cluster(df: pd.DataFrame, end_slots: tuple[int, ...], out_png: Path | None = None) -> plt.Figure:
    """3-hop: 고르게 놓은 배치 / 맨 끝에 모은 배치 / oracle(근거만)의 평균 정확도. x = 모델."""
    sweep = df[df["cond_mode"].isna()]
    positions = sweep[["cond_gold_pos", "cond_gold_pos2", "cond_gold_pos3"]]
    is_end = positions.isin(end_slots).all(axis=1)  # 세 근거가 모두 맨 끝 자리에 있는 행
    groups = [
        ("evenly spaced", sweep[~is_end]),
        ("all at end", sweep[is_end]),
        ("oracle", df[df["cond_mode"] == "oracle"]),
    ]
    models = sorted(df["model"].unique())
    width = 0.26
    fig, ax = plt.subplots(figsize=(2.6 * len(models) + 2, 4.2))
    for k, (label, part) in enumerate(groups):
        acc = part.groupby("model")["correct"].mean().reindex(models)
        xs = [i + (k - 1) * width for i in range(len(models))]
        bars = ax.bar(xs, acc, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    short_names = [model.split("/")[-1] for model in models]
    ax.set_xticks(range(len(models)), short_names, fontsize=8)
    ax.set_ylabel("Accuracy (best subspan EM)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out_png)
    return fig


def _save(fig: plt.Figure, out_png: Path | None) -> None:
    if out_png is None:
        return
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"plot -> {out_png}")


def export_summary(out_path: Path = SUMMARY_PATH) -> Path:
    """results/litm/*.jsonl 전체를 작은 요약 JSON 하나로 만든다 (리뷰 웹페이지가 읽는 파일).

    웹은 이 파일만 읽고 원본 jsonl은 읽지 않는다. 행 형식은 analysis.accuracy_summary_rows 참고.
    """
    rows = accuracy_summary_rows(load_all_results())
    summary = {
        "experiment": "lost-in-the-middle",
        "metric": "best_subspan_em",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"summary -> {out_path} ({len(rows)} rows)")
    return out_path
