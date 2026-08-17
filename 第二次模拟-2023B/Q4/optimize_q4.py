# -*- coding: utf-8 -*-
"""
问题 4 优化：λ-加权贪心扫描 → Pareto 前沿 → 熵权-TOPSIS 排序 → 推荐方案

思路
----
三个目标（总长 / 漏测 / 重叠率>20%）在测线间距上此消彼长，不存在单点最优，
应求 Pareto 前沿。方法：
  1) λ-扫描：间距 d(λ)=d_min+λ·(d_max-d_min)，λ∈[0,1] 扫出一族布线方案；
  2) Pareto 过滤：去掉被支配的解，得到权衡前沿；
  3) 熵权-TOPSIS：用数据自身离散度客观定权，对前沿解排序（无需主观权重）；
  4) 覆盖优先推荐：在前沿中选"漏测压到很小(≤1%)且总长最短"的解。

三项指标均为成本型（越小越好）。
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

from q4 import (load_data, greedy_lambda, compute_metrics, X_WEST, X_EAST, NM)

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

COLS = ["总长/海里", "漏测面积/%", "重叠率>20%长度/海里"]   # 均为成本型


def entropy_topsis(X):
    """熵权-TOPSIS。X: (m,3) 成本型指标矩阵，返回 (权重w, 贴近度C)。"""
    # 1) min-max 归一化（成本型：越小越好 → 归一化后越大越好）
    Xn = (X.max(axis=0) - X) / (X.max(axis=0) - X.min(axis=0) + 1e-12)
    # 2) 熵权法：指标离散度越大权重越高（客观定权，无主观）
    P = Xn / Xn.sum(axis=0)
    P = np.where(P == 0, 1e-12, P)
    e = -np.sum(P * np.log(P), axis=0) / np.log(len(X))
    w = (1 - e) / (1 - e).sum()
    # 3) TOPSIS：距正理想解最近、负理想解最远
    V = Xn * w
    A_pos, A_neg = V.max(axis=0), V.min(axis=0)
    D_pos = np.sqrt(((V - A_pos) ** 2).sum(axis=1))
    D_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
    C = D_neg / (D_pos + D_neg + 1e-12)
    return w, C


def pareto_filter(vals, eps=1e-9):
    """非支配过滤。vals:(m,3) 成本型。返回是否在 Pareto 前沿的布尔掩码。
    eps 容差避免浮点噪声把"数值并列"误判为支配。"""
    m = len(vals)
    front = np.ones(m, dtype=bool)
    for i in range(m):
        for j in range(m):
            if i != j and np.all(vals[j] <= vals[i] + eps) and np.any(vals[j] < vals[i] - eps):
                front[i] = False
                break
    return front


def main():
    x, y, Z = load_data()

    # ================= 1) λ-扫描解族 =================
    lams = np.linspace(0.0, 1.0, 21)
    rows = []
    for lam in lams:
        pos = greedy_lambda(x, y, Z, lam)
        m = compute_metrics(x, y, Z, pos)
        rows.append({
            "λ": round(lam, 3),
            "测线条数": m["n"],
            "总长/海里": round(m["L_total_nm"], 2),
            "总长/km": round(m["L_total_m"] / 1000, 2),
            "漏测面积/%": round(m["leakage_pct"], 3),
            "重叠率>20%长度/海里": round(m["overlap20_len_nm"], 2),
        })
    df = pd.DataFrame(rows)

    # ================= 2) Pareto 过滤 =================
    vals = df[COLS].values.astype(float)
    df["pareto"] = pareto_filter(vals)
    front = df[df["pareto"]].copy()

    # ================= 3) 熵权-TOPSIS（只在前沿上排序） =================
    w, C = entropy_topsis(front[COLS].values.astype(float))
    front = front.copy()
    front["贴近度C"] = np.round(C, 4)
    # 按贴近度降序排序；【保留原始 df 索引】，便于之后把 C 值正确写回对应 λ 行
    front = front.sort_values("贴近度C", ascending=False)
    best_topsis_idx = front.index[0]

    # ================= 4) 覆盖优先推荐 =================
    # 覆盖优先 = 覆盖作硬约束（漏测<=1%，近全覆盖），在此前提下总长最短
    near_full = front[front["漏测面积/%"] <= 1.0].sort_values("总长/海里")
    if len(near_full) == 0:
        near_full = front.sort_values(["漏测面积/%", "总长/海里"])
    best_cov_row = near_full.iloc[0]

    # ================= 输出 =================
    print("=" * 78)
    print("λ-扫描解族（21 个 λ，★=Pareto 前沿）")
    print(df.to_string(index=False))
    print("\n熵权（由数据离散度决定）：")
    for c, wv in zip(COLS, w):
        print(f"  {c}: {wv:.3f}")
    print("\nPareto 前沿（按贴近度C排序）：")
    print(front[[ "λ"] + COLS + ["贴近度C"]].to_string(index=False))
    print(f"\n[熵权-TOPSIS 最佳] λ={front.loc[best_topsis_idx,'λ']}, "
          f"总长={front.loc[best_topsis_idx,'总长/海里']}海里, "
          f"漏测={front.loc[best_topsis_idx,'漏测面积/%']}%, "
          f"重叠>20%={front.loc[best_topsis_idx,'重叠率>20%长度/海里']}海里")
    print(f"[覆盖优先推荐] λ={best_cov_row['λ']}, "
          f"总长={best_cov_row['总长/海里']}海里, "
          f"漏测={best_cov_row['漏测面积/%']}%, "
          f"重叠>20%={best_cov_row['重叠率>20%长度/海里']}海里")

    # ================= 保存 CSV =================
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q4_pareto.csv")
    df["熵权-TOPSIS贴近度"] = np.nan
    df.loc[front.index, "熵权-TOPSIS贴近度"] = front["贴近度C"].values   # 按原始索引对齐写回
    df["推荐"] = ""
    df.loc[best_topsis_idx, "推荐"] = "TOPSIS最佳"       # best_topsis_idx 即原始 df 索引
    df.loc[best_cov_row.name, "推荐"] = "覆盖优先"       # best_cov_row.name 亦为原始 df 索引
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n解族与排序已写入 {out}")

    # ================= 绘图 =================
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sc = ax.scatter(df["总长/海里"], df["漏测面积/%"], c=df["重叠率>20%长度/海里"],
                    cmap="viridis", s=55, alpha=0.9, edgecolor="k", lw=0.5, zorder=3)
    ax.scatter(front["总长/海里"], front["漏测面积/%"], facecolor="none", edgecolor="orange",
               s=160, lw=1.6, zorder=4, label="Pareto 前沿")
    ax.scatter(df["总长/海里"].iloc[0], df["漏测面积/%"].iloc[0], marker="o", s=120,
               c="lime", edgecolor="k", zorder=5, label="基线1(λ=0)")
    ax.scatter(df["总长/海里"].iloc[-1], df["漏测面积/%"].iloc[-1], marker="o", s=120,
               c="red", edgecolor="k", zorder=5, label="基线2(λ=1)")
    ax.scatter(front.loc[best_topsis_idx, "总长/海里"], front.loc[best_topsis_idx, "漏测面积/%"],
               marker="*", s=420, c="gold", edgecolor="k", zorder=6, label="熵权-TOPSIS最佳")
    ax.scatter(best_cov_row["总长/海里"], best_cov_row["漏测面积/%"],
               marker="*", s=320, c="deepskyblue", edgecolor="k", zorder=6, label="覆盖优先推荐")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("重叠率>20%长度 / 海里")
    ax.set_xlabel("测线总长度 / 海里")
    ax.set_ylabel("漏测面积 / %")
    ax.set_title("问题 4 优化：λ-扫描解族与 Pareto 前沿")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    figpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pareto_front.png")
    plt.savefig(figpath, dpi=140)
    print(f"Pareto 前沿图已保存 {figpath}")


if __name__ == "__main__":
    main()
