"""Accuracy-by-gold-position aggregation + U-curve plot (paper Figure 5 style)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .litm import RESULTS_DIR


def load_results(paths: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)
    n_err = int(df["error"].notna().sum())
    # A failed call is appended, then the successful retry is appended later -> keep last success per (model, uid).
    df = df[df["error"].isna()].drop_duplicates(["model", "uid"], keep="last")
    if n_err:
        print(f"note: {n_err} errored rows ignored (rerun the same command to retry them)")
    if "cond_mode" not in df:
        df["cond_mode"] = None
    return df


def _ci95(p: float, n: int) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")


def accuracy_by_position(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df["cond_mode"].isna()].groupby(["model", "cond_n_docs", "cond_gold_pos"])["correct"]
    out = g.agg(acc="mean", n="count").reset_index()
    out["ci95"] = [_ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


def accuracy_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """One row per condition: closedbook, oracle, and each '<n>docs @ gold <pos+1>' (1-indexed like the paper)."""
    label = df["cond_mode"].where(
        df["cond_mode"].notna(),
        df["cond_n_docs"].astype(int).astype(str) + "docs @ gold " + (df["cond_gold_pos"].astype(int) + 1).astype(str),
    )
    keys = ["model", "cond_n_docs", "cond_gold_pos", "condition"]  # n_docs/pos keep order: closedbook, oracle, 1, 5, 10...
    out = df.assign(condition=label).groupby(keys)["correct"].agg(acc="mean", n="count").reset_index()
    out = out.drop(columns=["cond_n_docs", "cond_gold_pos"])
    out["ci95"] = [_ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


def u_shape_test(df: pd.DataFrame, n_docs: int, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Is accuracy at the first and last gold position higher than in the middle? One row per model.

    primacy = acc(first) - acc(middle), recency = acc(last) - acc(middle), where middle is the mean over
    the swept positions in the middle third. Paired bootstrap over questions (same questions at every
    position, so position effects aren't confounded with question difficulty). u_shape = both 95% CI
    lower bounds > 0. Positions are 1-indexed in the output.
    """
    sweep = df[df["cond_mode"].isna() & (df["cond_n_docs"] == n_docs)]
    first, last = 0, n_docs - 1
    rng = np.random.default_rng(seed)
    rows = []
    for model, g in sweep.groupby("model"):
        wide = g.pivot_table(index="cond_q_idx", columns="cond_gold_pos", values="correct")
        middle = [p for p in wide.columns if n_docs // 3 <= p < n_docs - n_docs // 3]
        if first not in wide or last not in wide or not middle:
            raise ValueError(f"{model}: need positions {first + 1}, {last + 1} and one in the middle third")
        wide = wide.dropna(subset=[first, last, *middle])  # questions answered at every needed position
        f, l, m = wide[first].to_numpy(), wide[last].to_numpy(), wide[middle].mean(axis=1).to_numpy()
        boot = rng.integers(0, len(wide), (n_boot, len(wide)))

        def ci(x: np.ndarray) -> tuple[float, float]:
            lo, hi = np.percentile(x[boot].mean(axis=1), [2.5, 97.5])
            return float(lo), float(hi)

        (p_lo, p_hi), (r_lo, r_hi) = ci(f - m), ci(l - m)
        rows.append({
            "model": model, "n_q": len(wide), "middle": f"{middle[0] + 1}-{middle[-1] + 1}",
            "acc_first": f.mean(), "acc_middle": m.mean(), "acc_last": l.mean(),
            "primacy": (f - m).mean(), "primacy_lo": p_lo, "primacy_hi": p_hi,
            "recency": (l - m).mean(), "recency_lo": r_lo, "recency_hi": r_hi,
            "u_shape": p_lo > 0 and r_lo > 0,
        })
    return pd.DataFrame(rows)


SUMMARY_PATH = RESULTS_DIR.parent / "summary" / "litm.json"


def export_summary(out_path: Path = SUMMARY_PATH) -> Path:
    """Aggregate every results/litm/*.jsonl into one small JSON for the review page.

    The web reads only this file (never the raw JSONL). Row shape:
      {model, mode: "closedbook"|"oracle"|"sweep", n_docs, gold_pos (1-indexed, null for baselines), acc, n, ci95}
    """
    df = load_results(sorted(RESULTS_DIR.glob("*.jsonl")))
    keys = ["model", "cond_mode", "cond_n_docs", "cond_gold_pos"]
    g = df.groupby(keys, dropna=False)["correct"].agg(acc="mean", n="count").reset_index()
    rows = [
        {
            "model": r.model,
            "mode": r.cond_mode if isinstance(r.cond_mode, str) else "sweep",
            "n_docs": int(r.cond_n_docs),
            "gold_pos": None if isinstance(r.cond_mode, str) else int(r.cond_gold_pos) + 1,
            "acc": round(float(r.acc), 4),
            "n": int(r.n),
            "ci95": round(_ci95(r.acc, r.n), 4),
        }
        for r in g.itertuples()
    ]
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


def plot_u_curve(df: pd.DataFrame, summary: pd.DataFrame, out_png: Path | None = None) -> plt.Figure:
    refs = df[df["cond_mode"].notna()].groupby(["model", "cond_mode"])["correct"].mean()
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
        fig.savefig(out_png, dpi=150)
        print(f"plot -> {out_png}")
    return fig
