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


# ── 실험 간 비교 (MuSiQue 합친 문단 vs 나눈 문단) ─────────────────────
def baseline_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """MuSiQue 기준선 정확도: (hop 설정, 조건)별 acc·n·ci95. 여러 데이터셋의 결과를 합친 df 를 받는다.

    hop 설정 = "2-hop" / "3hop1"(체인) / "3hop2"(합류).
    조건 = closed-book / oracle (합친 1문서) / oracle (원본대로 hop별 문서, hop 순) / oracle (같은 문서, 역순).
    """
    base = df[df["cond_mode"].notna() & df["uid"].str.startswith("musique")].copy()
    prefix = base["uid"].str.split("/").str[0]  # musique2hop, musique3hop_split ...
    hops = prefix.str.extract(r"musique(\d)hop")[0].astype(int)
    if "cond_hop_type" in base:
        hop_setting = base["cond_hop_type"].where(hops >= 3, "2-hop")
    else:
        hop_setting = pd.Series("2-hop", index=base.index)

    labels = []
    for p, mode in zip(prefix, base["cond_mode"]):
        split = p.endswith("_split")
        if mode == "closedbook":
            labels.append("closed-book")
        elif mode == "oracle" and not split:
            labels.append("oracle: merged 1 doc")
        elif mode == "oracle":
            labels.append("oracle: separate docs, hop order")
        else:
            labels.append("oracle: separate docs, reversed")
    base = base.assign(hop_setting=hop_setting, condition=labels)
    out = base.groupby(["model", "hop_setting", "condition"])["correct"].agg(acc="mean", n="count").reset_index()
    out["ci95"] = [ci95(a, n) for a, n in zip(out["acc"], out["n"])]
    return out


def hop_position_effect(pairs: pd.DataFrame, grid: tuple[int, ...]) -> pd.DataFrame:
    """정답 2개 실험에서 hop 하나의 위치만 볼 때의 정확도 (나머지 hop 의 위치는 격자 전체에 대해 평균).

    pairs = pair_accuracy() 결과. 격자(grid, 0-indexed) 위의 쌍만 쓴다 (인접 쌍은 격자 밖이라 제외).
    열: model, hop("hop1 (bridge)" / "hop2 (answer)"), position(0-indexed), acc
    """
    on_grid = pairs[pairs["cond_gold_pos"].isin(grid) & pairs["cond_gold_pos2"].isin(grid)]
    rows = []
    for model, g in on_grid.groupby("model"):
        for hop, col in (("hop1 (bridge)", "cond_gold_pos"), ("hop2 (answer)", "cond_gold_pos2")):
            for pos, h in g.groupby(col):
                rows.append({"model": model, "hop": hop, "position": int(pos), "acc": float(h["acc"].mean())})
    return pd.DataFrame(rows)


def packaging_test(merged: pd.DataFrame, separate: pd.DataFrame,
                   matches: list[tuple[str, int, list[tuple[int, int]]]],
                   n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """같은 자리, 다른 포장: 근거를 합친 문서 1개로 둘 때 vs 원본대로 두 문서를 바로 붙여 둘 때. 같은 질문끼리 짝지어 비교.

    merged = 합친 실험(musique2hop) 결과, separate = 원본 문단 실험(musique2hop_split) 결과. 모델이 하나라고 가정.
    matches = [(이름, 합친 문서 위치, [붙인 두 문서 배치 (hop1, hop2), ...]), ...]  (위치는 0-indexed)
      붙인 배치가 여럿이면(두 순서) 질문마다 평균 낸다. 이름 "oracle" 은 위치 대신 oracle 조건끼리 비교한다.
    열: name, n_q, merged_acc, separate_acc, diff(합친 - 붙인), lo, hi
    """
    rng = np.random.default_rng(seed)
    merged = _with_gold_pos2(merged)
    separate = _with_gold_pos2(separate)
    rows = []
    for name, merged_pos, pairs in matches:
        if name == "oracle":
            a = merged[merged["cond_mode"] == "oracle"].set_index("cond_q_idx")["correct"]
            parts = [separate[separate["cond_mode"] == "oracle"].set_index("cond_q_idx")["correct"]]
        else:
            in_merged = merged["cond_mode"].isna() & (merged["cond_gold_pos"] == merged_pos)
            a = merged[in_merged].set_index("cond_q_idx")["correct"]
            parts = []
            for hop1_pos, hop2_pos in pairs:
                in_sep = (separate["cond_mode"].isna() & (separate["cond_gold_pos"] == hop1_pos)
                          & (separate["cond_gold_pos2"] == hop2_pos))
                parts.append(separate[in_sep].set_index("cond_q_idx")["correct"])
        joined = pd.concat([a] + parts, axis=1).dropna()  # 두 실험 모두에 남은 질문만
        merged_q = joined.iloc[:, 0]
        separate_q = joined.iloc[:, 1:].mean(axis=1)
        diff = (merged_q - separate_q).to_numpy()
        boot = rng.integers(0, len(diff), (n_boot, len(diff)))
        lo, hi = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5])
        rows.append({"name": name, "n_q": len(diff), "merged_acc": float(merged_q.mean()),
                     "separate_acc": float(separate_q.mean()), "diff": float(diff.mean()),
                     "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows)


# ── 정답 3개 (MuSiQue 3-hop 을 나눈 실험): 세 자리의 순열 ────────────
def _three_hop_sweep(df: pd.DataFrame) -> pd.DataFrame:
    """정답 문서 3개 배치 행만, hop 설정 열(hop_setting: 3hop1/3hop2)을 붙여서."""
    df = _with_gold_pos2(df)
    sweep = df[df["cond_mode"].isna() & df["cond_gold_pos3"].notna()]
    return sweep.assign(hop_setting=sweep["cond_hop_type"])


def _by_hop_setting(sweep: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """전체("all") + 질문 유형별(3hop1 체인, 3hop2 합류)로 나눈 목록."""
    groups = [("all", sweep)]
    for setting, g in sweep.groupby("hop_setting"):
        groups.append((setting, g))
    return groups


def permutation_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """3-hop 배치별 정확도. 열: model, hop_setting(all/3hop1/3hop2), hop3_pos(0-indexed), hop1_first, acc, n, ci95.

    세 자리 순열 설계에서 배치 = (hop3(답 문서) 위치) × (hop1 이 hop2 보다 앞인가).
    """
    rows = []
    for setting, g in _by_hop_setting(_three_hop_sweep(df)):
        g = g.assign(hop1_first=g["cond_gold_pos"] < g["cond_gold_pos2"])
        keys = ["model", "cond_gold_pos3", "hop1_first"]
        agg = g.groupby(keys)["correct"].agg(acc="mean", n="count").reset_index()
        for r in agg.itertuples():
            rows.append({"model": r.model, "hop_setting": setting, "hop3_pos": int(r.cond_gold_pos3),
                         "hop1_first": bool(r.hop1_first), "acc": float(r.acc), "n": int(r.n),
                         "ci95": ci95(r.acc, r.n)})
    return pd.DataFrame(rows)


def end_cluster_test(df: pd.DataFrame, end_slots: tuple[int, ...], n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """3-hop 세 근거를 맨 끝에 모은 배치와 고르게 놓은 배치의 짝지은 비교. (모델, hop 설정, 비교)마다 한 줄.

    end_slots = 맨 끝 세 자리 (0-indexed). 근거가 모두 이 안에 있으면 '맨 끝', 아니면 '고른 배치'로 본다.
    비교 (질문마다 정답률의 차이 → 질문 bootstrap 95% CI):
      end_vs_even        : 맨 끝 배치 평균 - 고른 배치 평균
      end_vs_even_ans20  : 같은 비교를 답 문서가 마지막 자리인 배치끼리만 (다리 문서의 자리만 다름)
      loss_even, loss_end: oracle(근거만) - 각 배치 평균 = 컨텍스트 손실
    """
    rng = np.random.default_rng(seed)
    last = max(end_slots)
    rows = []
    for setting, g in _by_hop_setting(_three_hop_sweep(df)):
        for model, h in g.groupby("model"):
            wide = h.pivot_table(index="cond_q_idx", columns=["cond_gold_pos", "cond_gold_pos2", "cond_gold_pos3"],
                                 values="correct").dropna()  # 모든 배치를 답한 질문만
            end_cols = []
            even_cols = []
            for col in wide.columns:
                if set(col) == set(end_slots):
                    end_cols.append(col)
                else:
                    even_cols.append(col)
            if wide.empty or not end_cols or not even_cols:
                continue
            end_last_cols = [col for col in end_cols if col[2] == last]    # 답 문서(hop3)가 마지막 자리
            even_last_cols = [col for col in even_cols if col[2] == last]

            is_oracle = (df["model"] == model) & (df["cond_mode"] == "oracle")
            oracle = df[is_oracle].set_index("cond_q_idx")["correct"].reindex(wide.index)
            end = wide[end_cols].mean(axis=1)
            even = wide[even_cols].mean(axis=1)
            diffs = {
                "end_vs_even": end - even,
                "end_vs_even_ans20": wide[end_last_cols].mean(axis=1) - wide[even_last_cols].mean(axis=1),
                "loss_even": oracle - even,
                "loss_end": oracle - end,
            }
            for contrast, diff_by_question in diffs.items():
                diff = diff_by_question.dropna().to_numpy()
                if len(diff) == 0:
                    continue
                boot = rng.integers(0, len(diff), (n_boot, len(diff)))
                lo, hi = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5])
                rows.append({"model": model, "hop_setting": setting, "contrast": contrast, "n_q": len(diff),
                             "effect": float(diff.mean()), "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows)


def permutation_test(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """3-hop 세 자리 순열 설계의 짝지은 비교. (모델, hop 설정, 비교)마다 한 줄.

    같은 세 자리를 쓰므로 근거 간 거리와 '가장 안 보이는 근거'는 모든 배치에서 같다. 달라지는 것은
    어느 hop 이 어느 자리에 있느냐뿐이다. 비교 (질문마다 배치 평균의 차이 → 질문 bootstrap 95% CI):
      answer_at_end : hop3(답 문서)가 맨 뒤 자리인 배치 - 나머지 배치
      hop1_first    : hop1 이 hop2 보다 앞인 배치 - 뒤인 배치 (추론 순서 중 앞 두 단계)
      forward_vs_rev: 완전 정방향(hop1<hop2<hop3) - 완전 역방향(hop3<hop2<hop1)
    """
    rng = np.random.default_rng(seed)
    rows = []
    for setting, g in _by_hop_setting(_three_hop_sweep(df)):
        for model, h in g.groupby("model"):
            wide = h.pivot_table(index="cond_q_idx", columns=["cond_gold_pos", "cond_gold_pos2", "cond_gold_pos3"],
                                 values="correct").dropna()  # 모든 배치를 답한 질문만
            if wide.empty:
                continue
            last = max(max(c) for c in wide.columns)
            groups: dict[str, tuple[list, list]] = {"answer_at_end": ([], []), "hop1_first": ([], []),
                                                     "forward_vs_rev": ([], [])}
            for col in wide.columns:
                p1, p2, p3 = col
                groups["answer_at_end"][0 if p3 == last else 1].append(col)
                groups["hop1_first"][0 if p1 < p2 else 1].append(col)
                if p1 < p2 < p3:
                    groups["forward_vs_rev"][0].append(col)
                elif p1 > p2 > p3:
                    groups["forward_vs_rev"][1].append(col)
            for contrast, (yes, no) in groups.items():
                if not yes or not no:
                    continue
                diff = (wide[yes].mean(axis=1) - wide[no].mean(axis=1)).to_numpy()  # 질문별 차이
                boot = rng.integers(0, len(diff), (n_boot, len(diff)))
                lo, hi = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5])
                rows.append({"model": model, "hop_setting": setting, "contrast": contrast, "n_q": len(diff),
                             "effect": float(diff.mean()), "lo": float(lo), "hi": float(hi)})
    return pd.DataFrame(rows)
