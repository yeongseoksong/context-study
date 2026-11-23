"""결과 집계와 시각화: 조건·위치별 정확도, U자 판정, U자 곡선 그래프(논문 Figure 5 형식), 요약 JSON 내보내기."""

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
    """결과 jsonl 파일들을 하나의 표로 읽는다. 에러 난 줄은 빼고, (모델, uid)마다 마지막 성공 결과만 남긴다.

    주요 열: model, uid, cond_n_docs, cond_gold_pos(0-indexed), cond_q_idx, cond_mode, correct(1.0/0.0)
    cond_mode: "closedbook" / "oracle", 위치 sweep 문항은 비어 있음(NaN).
    """
    df = pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)
    n_err = int(df["error"].notna().sum())
    # 실패한 호출이 먼저 기록되고, 재실행으로 성공한 결과가 나중에 덧붙는다 → 마지막 성공만 사용
    df = df[df["error"].isna()].drop_duplicates(["model", "uid"], keep="last")
    if n_err:
        print(f"note: {n_err} errored rows ignored (rerun the same command to retry them)")
    if "cond_mode" not in df:
        df["cond_mode"] = None
    return df


def _ci95(p: float, n: int) -> float:
    """정확도 p, 문항 수 n일 때 95% 신뢰구간 반폭 (정규근사). 100문항이면 최대 약 ±0.10."""
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")


def accuracy_by_position(df: pd.DataFrame) -> pd.DataFrame:
    """위치 sweep 문항만 모아 (모델, 문서 수, 정답 위치)별 정확도·문항 수·95% CI. 그래프용."""
    g = df[df["cond_mode"].isna()].groupby(["model", "cond_n_docs", "cond_gold_pos"])["correct"]
    out = g.agg(acc="mean", n="count").reset_index()
    out["ci95"] = [_ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


def accuracy_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """조건마다 한 줄: closedbook, oracle, '20docs @ gold 1' ... (위치는 논문처럼 1-indexed)."""
    label = df["cond_mode"].where(
        df["cond_mode"].notna(),
        df["cond_n_docs"].astype(int).astype(str) + "docs @ gold " + (df["cond_gold_pos"].astype(int) + 1).astype(str),
    )
    # n_docs, gold_pos로 정렬해서 closedbook → oracle → 위치 1, 2, ... 순서가 되게 한다
    keys = ["model", "cond_n_docs", "cond_gold_pos", "condition"]
    out = df.assign(condition=label).groupby(keys)["correct"].agg(acc="mean", n="count").reset_index()
    out = out.drop(columns=["cond_n_docs", "cond_gold_pos"])
    out["ci95"] = [_ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


def u_shape_test(df: pd.DataFrame, n_docs: int, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """정답 문서가 처음/끝에 있을 때 가운데보다 정확도가 높은가? (= U자인가) 모델마다 한 줄.

    - primacy = acc(처음) - acc(가운데),  recency = acc(끝) - acc(가운데)
    - 가운데 = 실험한 위치 중 가운데 1/3 구간의 평균 (20문서면 위치 7~14).
    - 모든 위치에 같은 질문을 썼으므로 '같은 질문끼리' 짝지어 비교한다 (paired bootstrap).
      질문 난이도 차이가 상쇄되어 위치별 CI를 따로 볼 때보다 훨씬 민감하다.
    - u_shape = primacy와 recency의 95% CI 하한이 모두 0보다 크면 True.
    - 출력의 위치 표기는 1-indexed.
    """
    sweep = df[df["cond_mode"].isna() & (df["cond_n_docs"] == n_docs)]
    first, last = 0, n_docs - 1
    rng = np.random.default_rng(seed)
    rows = []
    for model, g in sweep.groupby("model"):
        # 행 = 질문, 열 = 정답 위치, 값 = 정답 여부(1/0)
        wide = g.pivot_table(index="cond_q_idx", columns="cond_gold_pos", values="correct")
        middle = [p for p in wide.columns if n_docs // 3 <= p < n_docs - n_docs // 3]
        if first not in wide or last not in wide or not middle:
            raise ValueError(f"{model}: need positions {first + 1}, {last + 1} and one in the middle third")
        wide = wide.dropna(subset=[first, last, *middle])  # 필요한 위치를 모두 답한 질문만 사용
        f, l, m = wide[first].to_numpy(), wide[last].to_numpy(), wide[middle].mean(axis=1).to_numpy()

        # bootstrap: 질문을 복원추출로 n_boot번 다시 뽑아 차이의 분포를 만든다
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
    """results/litm/*.jsonl 전체를 작은 요약 JSON 하나로 만든다 (리뷰 웹페이지가 읽는 파일).

    웹은 이 파일만 읽고 원본 jsonl은 읽지 않는다. 각 행:
      {model, mode: "closedbook"|"oracle"|"sweep", n_docs, gold_pos (1-indexed, 기준선은 null), acc, n, ci95}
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
    """정답 위치(x) vs 정확도(y) 그래프. 문서 수마다 패널 하나, 모델마다 선 하나.

    오차막대 = 95% CI, 점선 = closed-book(문서 없이), 파선 = oracle(정답 문서만). 색은 모델별로 같다.
    summary 는 accuracy_by_position(df) 결과.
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
        fig.savefig(out_png, dpi=150)
        print(f"plot -> {out_png}")
    return fig
