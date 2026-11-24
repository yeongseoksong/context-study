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
