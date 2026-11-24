"""[결과 계층] 집계와 통계: 조건·위치별 정확도, U자 판정. DataFrame을 받아 DataFrame을 돌려준다 (파일 I/O 없음).

입력 df 는 store.load_results() 결과.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def ci95(p: float, n: int) -> float:
    """정확도 p, 문항 수 n일 때 95% 신뢰구간 반폭 (정규근사). 100문항이면 최대 약 ±0.10."""
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")


def accuracy_by_position(df: pd.DataFrame) -> pd.DataFrame:
    """위치 sweep 문항만 모아 (모델, 문서 수, 정답 위치)별 정확도·문항 수·95% CI. 그래프용."""
    df = _with_gold_pos2(df)
    single = df["cond_mode"].isna() & df["cond_gold_pos2"].isna()  # 정답 문서 1개짜리 위치 sweep 만
    g = df[single].groupby(["model", "cond_n_docs", "cond_gold_pos"])["correct"]
    out = g.agg(acc="mean", n="count").reset_index()
    out["ci95"] = [ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


EXTRA_POS_COLS = ("cond_gold_pos2", "cond_gold_pos3")  # 정답 문서가 2·3개인 실험의 hop2·hop3 위치


def _with_gold_pos2(df: pd.DataFrame) -> pd.DataFrame:
    """hop2·hop3 위치 열(cond_gold_pos2, cond_gold_pos3)이 없으면 비어 있는(NaN) 열로 붙인다."""
    for col in EXTRA_POS_COLS:
        if col not in df:
            df = df.assign(**{col: np.nan})  # assign(**{...}) ≈ 객체 spread 로 열 이름을 변수로 지정
    return df


def accuracy_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """조건마다 한 줄: closedbook, oracle, oracle_rev, '20docs @ gold 1', 정답 2·3개면 '20docs @ gold 1+5(+20)' (1-indexed)."""
    df = _with_gold_pos2(df)
    pos_label = (df["cond_gold_pos"].fillna(-1).astype(int) + 1).astype(str)
    for col in EXTRA_POS_COLS:
        has_pos = df[col].notna()
        extra_label = "+" + (df[col].fillna(-1).astype(int) + 1).astype(str)
        pos_label = pos_label.where(~has_pos, pos_label + extra_label)
    label = df["cond_mode"].where(
        df["cond_mode"].notna(),
        df["cond_n_docs"].astype(int).astype(str) + "docs @ gold " + pos_label,
    )
    keys = ["model", "condition"]
    out = df.assign(condition=label).groupby(keys)["correct"].agg(acc="mean", n="count").reset_index()
    out["ci95"] = [ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """조건(행) × 모델(열) 정확도 표. 행 순서: closedbook, oracle, 문서 수·위치 오름차순 (gold 1, 2, ...)."""
    acc = accuracy_by_condition(df)

    def order(label: str) -> tuple[int, ...]:
        baselines = ["closedbook", "oracle", "oracle_rev"]
        if label in baselines:
            return (-len(baselines) + baselines.index(label),)
        n, positions = label.split("docs @ gold ")  # positions: "5" 또는 "1+5"
        key = [int(n)]
        for pos in positions.split("+"):
            key.append(int(pos))
        return tuple(key)

    rows = sorted(acc["condition"].unique(), key=order)
    return acc.pivot(index="condition", columns="model", values="acc").reindex(rows)


def accuracy_summary_rows(df: pd.DataFrame) -> list[dict]:
    """(모델, 모드, 문서 수, 위치)별 정확도를 요약 JSON 행 형식으로. report.export_summary 가 쓴다.

    행: {dataset, model, mode: "closedbook"|"oracle"|"sweep", n_docs, gold_pos (1-indexed, 기준선은 None),
         gold_pos2·gold_pos3 (정답 문서가 2·3개인 실험의 hop2·hop3 위치, 아니면 None), acc, n, ci95}
    dataset 은 uid 접두사 (litm = 논문 NQ, musique2hop = MuSiQue 2-hop). 같은 모델 파일에 섞여 있으므로 이걸로 나눈다.
    """
    df = _with_gold_pos2(df)
    df = df.assign(dataset=df["uid"].str.split("/").str[0])  # "musique2hop/oracle/3" → "musique2hop"
    keys = ["dataset", "model", "cond_mode", "cond_n_docs", "cond_gold_pos", "cond_gold_pos2", "cond_gold_pos3"]
    g = df.groupby(keys, dropna=False)["correct"].agg(acc="mean", n="count").reset_index()
    return [
        {
            "dataset": r.dataset,
            "model": r.model,
            "mode": r.cond_mode if isinstance(r.cond_mode, str) else "sweep",
            "n_docs": int(r.cond_n_docs),
            "gold_pos": None if isinstance(r.cond_mode, str) else int(r.cond_gold_pos) + 1,
            "gold_pos2": None if isinstance(r.cond_mode, str) or pd.isna(r.cond_gold_pos2) else int(r.cond_gold_pos2) + 1,
            "gold_pos3": None if isinstance(r.cond_mode, str) or pd.isna(r.cond_gold_pos3) else int(r.cond_gold_pos3) + 1,
            "acc": round(float(r.acc), 4),
            "n": int(r.n),
            "ci95": round(ci95(r.acc, r.n), 4),
        }
        for r in g.itertuples()
    ]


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


# ── 정답 문서 2개 (MuSiQue 2-hop 을 나눈 실험) ─────────────────────────
def pair_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """정답 문서 2개 실험: (모델, hop1 위치, hop2 위치)별 정확도·문항 수·95% CI. 위치는 0-indexed 그대로.

    열: model, cond_gold_pos(hop1), cond_gold_pos2(hop2), acc, n, ci95, order("hop1→hop2"/"hop2→hop1"), distance
    """
    df = _with_gold_pos2(df)
    pairs = df[df["cond_mode"].isna() & df["cond_gold_pos2"].notna() & df["cond_gold_pos3"].isna()]  # 정답 2개 배치만
    g = pairs.groupby(["model", "cond_gold_pos", "cond_gold_pos2"])["correct"]
    out = g.agg(acc="mean", n="count").reset_index()
    out["ci95"] = [ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    hop1_first = out["cond_gold_pos"] < out["cond_gold_pos2"]
    out["order"] = np.where(hop1_first, "hop1→hop2", "hop2→hop1")
    out["distance"] = (out["cond_gold_pos"] - out["cond_gold_pos2"]).abs().astype(int)
    return out


def order_test(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """정답 문서 2개가 같은 두 자리에 있을 때, hop1이 앞(hop1→hop2)인 쪽이 더 잘 맞히는가? 모델마다 한 줄.

    - 같은 자리 쌍 {i, j} 의 두 순서 (i, j) 와 (j, i) 를 같은 질문끼리 짝지어 차이를 본다 (u_shape_test 처럼 paired).
    - effect = acc(hop1→hop2) - acc(hop2→hop1), 실험한 모든 자리 쌍 평균. 95% CI 는 질문 bootstrap.
    - 양수면 '읽는 순서대로 놓였을 때' 유리하다는 뜻.
    """
    df = _with_gold_pos2(df)
    pairs = df[df["cond_mode"].isna() & df["cond_gold_pos2"].notna() & df["cond_gold_pos3"].isna()]  # 정답 2개 배치만
    rng = np.random.default_rng(seed)
    rows = []
    for model, g in pairs.groupby("model"):
        wide = g.pivot_table(index="cond_q_idx", columns=["cond_gold_pos", "cond_gold_pos2"], values="correct")
        diffs = []
        for (i, j) in wide.columns:
            if i < j and (j, i) in wide.columns:
                diffs.append(wide[(i, j)] - wide[(j, i)])  # 질문별 차이 (Series)
        if not diffs:
            continue
        per_q = pd.concat(diffs, axis=1).dropna().mean(axis=1).to_numpy()  # 질문마다 자리 쌍 평균
        boot = rng.integers(0, len(per_q), (n_boot, len(per_q)))
        lo, hi = np.percentile(per_q[boot].mean(axis=1), [2.5, 97.5])
        rows.append({"model": model, "n_q": len(per_q), "n_pairs": len(diffs),
                     "effect": float(per_q.mean()), "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows)
