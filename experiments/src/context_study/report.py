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


def plot_pair_heatmap(df: pd.DataFrame, pairs: pd.DataFrame, out_png: Path | None = None) -> plt.Figure:
    """정답 문서 2개 실험: hop1 위치(행) × hop2 위치(열) 정확도 히트맵. 모델마다 패널 하나.

    칸 숫자 = 정확도, 색 범위 = 배치 정확도의 최소~최대, 제목에 closed-book / oracle 기준선. 위치는 1-indexed.
    df 는 store.load_results() 결과, pairs 는 analysis.pair_accuracy(df) 결과.
    """
    refs = df[df["cond_mode"].notna()].groupby(["model", "cond_mode"])["correct"].mean()
    models = sorted(pairs["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), squeeze=False)
    for ax, model in zip(axes[0], models):
        sub = pairs[pairs["model"] == model]
        grid = sub.pivot(index="cond_gold_pos", columns="cond_gold_pos2", values="acc")
        # 색 범위 = 이 모델의 배치 정확도 범위 (0~1 로 두면 배치 간 차이가 안 보인다). 칸 숫자가 실제 값.
        image = ax.imshow(grid.to_numpy(), cmap="viridis", vmin=sub["acc"].min(), vmax=sub["acc"].max())
        ax.set_xticks(range(len(grid.columns)), [str(int(c) + 1) for c in grid.columns])
        ax.set_yticks(range(len(grid.index)), [str(int(r) + 1) for r in grid.index])
        for y in range(len(grid.index)):
            for x in range(len(grid.columns)):
                value = grid.iat[y, x]
                if pd.notna(value):
                    middle = (sub["acc"].min() + sub["acc"].max()) / 2
                    ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7,
                            color="black" if value > middle else "white")
        cb = refs.get((model, "closedbook"), float("nan"))
        oracle = refs.get((model, "oracle"), float("nan"))
        oracle_rev = refs.get((model, "oracle_rev"), float("nan"))
        ax.set_title(f"{model}\nclosed-book {cb:.2f} | oracle(2 docs) {oracle:.2f} | reversed {oracle_rev:.2f}", fontsize=8)
        ax.set_xlabel("Position of hop-2 document (1-indexed)")
        ax.set_ylabel("Position of hop-1 document (1-indexed)")
        fig.colorbar(image, ax=ax, label="Accuracy (best subspan EM)")
    fig.tight_layout()
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150)
        print(f"plot -> {out_png}")
    return fig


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


def plot_hop_position_effect(effect: pd.DataFrame, single_curve: pd.DataFrame, out_png: Path | None = None) -> plt.Figure:
    """정답 2개 실험: hop1(다리) 위치만 / hop2(답이 든 문서) 위치만 바꿀 때의 정확도, 그리고 합친 문단 1개의 U자.

    effect = analysis.hop_position_effect(), single_curve = 합친 실험의 analysis.accuracy_by_position().
    x 는 1-indexed 위치. 나눈 실험은 20문서, 합친 실험은 19문서.
    """
    models = sorted(effect["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.5), squeeze=False)
    for ax, model in zip(axes[0], models):
        curve = single_curve[single_curve["model"] == model]
        ax.plot(curve["cond_gold_pos"] + 1, curve["acc"], color="gray", alpha=0.6, marker=".",
                label="merged 1 doc at position (19 docs)")
        for hop, g in effect[effect["model"] == model].groupby("hop"):
            ax.plot(g["position"] + 1, g["acc"], marker="o", label=f"separate docs: {hop} at position (20 docs)")
        ax.set_xlabel("Position (1-indexed)")
        ax.set_ylabel("Accuracy (best subspan EM)")
        ax.set_title(f"Which hop's position matters?\n{model}", fontsize=9)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out_png)
    return fig


def plot_packaging(table: pd.DataFrame, title: str, out_png: Path | None = None) -> plt.Figure:
    """같은 자리, 다른 포장: 합친 문서 1개 vs 붙인 두 문서의 정확도 막대 + 막대 위에 짝지은 차이 [95% CI].

    table = analysis.packaging_test() 결과 (행 순서대로 x 축).
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = list(range(len(table)))
    width = 0.38
    merged_bars = ax.bar([x - width / 2 for x in xs], table["merged_acc"], width, label="merged: 1 doc (hops joined)")
    sep_bars = ax.bar([x + width / 2 for x in xs], table["separate_acc"], width,
                      label="separate: 2 adjacent docs (avg of both orders)")
    ax.bar_label(merged_bars, fmt="%.2f", fontsize=7, padding=2)
    ax.bar_label(sep_bars, fmt="%.2f", fontsize=7, padding=2)
    for x, r in zip(xs, table.itertuples()):
        top = max(r.merged_acc, r.separate_acc) + 0.06
        ax.text(x, top, f"diff {r.diff:+.3f}\n[{r.lo:+.3f}, {r.hi:+.3f}]", ha="center", fontsize=7)
    ax.set_xticks(xs, list(table["name"]))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy (best subspan EM)")
    ax.set_title(f"Same position, different packaging (paired by question, n={int(table['n_q'].min())})\n{title}",
                 fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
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
