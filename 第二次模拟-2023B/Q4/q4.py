# -*- coding: utf-8 -*-
"""
2023 国赛 B 题 —— 问题 4：基于实测离散地形的多波束测线设计（基线模型）

思路
----
在真实地形（附件.xlsx，南北 5 海里 × 东西 4 海里，网格 0.02 海里）上布设多波束测线。
基线模型采用工程上最常用、最稳妥的方案：**南北向平行直线测线**（沿等深线走向，使每条
测线横截面上的地形坡度最大、覆盖宽度最大），自西向东逐条推进。

本脚本提供两种布测方式（共享同一套几何与指标口径）：
  1) 离散版 greedy_lines：测线限制在原始网格列上（0.02 海里整数倍）；
  2) 连续版 greedy_cont：用双线性插值把离散水深构建为连续水深场（穿过全部测深点），
     测线可放在任意东西向位置，宽度/坡度在连续场上评估——这是优化阶段的评估基础。

几何模型（每测线上每个 y 位置，取局部水深与局部横向坡度，复用问题1公式）
----
    对南北向测线，横截面方向即东西方向。设局部横向坡度 g = dD/dx (m/m)：
        东侧半宽 wE = D·k / (1 - g·k)      (下坡侧，宽)
        西侧半宽 wW = D·k / (1 + g·k)      (上坡侧，窄)
        覆盖宽度 W  = wE + wW
    其中 k = tan(半开角) = tan(60°)。
    （g>0 表示向东变深；地形平缓处 |g|·k < 1 恒成立。）

三项指标
----
    (1) 测线总长度 L = 条数 × 5 海里
    (2) 漏测面积百分比：网格单元未被任何条带覆盖的比例
    (3) 重叠率 >20% 部分的总长度：相邻两条带之间，重叠率 η = 重叠宽度 / 当前条带宽 W，
        逐 y 统计 η>20% 的区段长度，累加所有相邻条带对。

口径约定（与 Q1/Q3 全题统一）
--------------------------
  * wE、wW、W 均为【水平投影】宽度；测线间距 d 为【水平间距】，一律不做 cos(alpha) 投影；
  * 重叠率 η = 重叠宽度/当前(东侧)条带宽 W_b；
  * 连续水深场只是"任意位置评估覆盖宽度"的建模工具，原始网格点仍为数据真值，
    漏测/重叠率等指标仍在原始网格上判定（插值不会"抹掉"漏测）。
"""
import os
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

_BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(_BASE, "..", "附件.xlsx")

NM = 1852.0                 # 1 海里 = 1852 米
THETA_DEG = 120.0           # 换能器开角
K = np.tan(np.radians(THETA_DEG) / 2.0)   # tan(60°)
X_WEST, X_EAST = 0.0, 4.0   # 海域东西边界 / 海里
Y_NORTH = 5.0               # 海域南北长度 / 海里


def load_data(path=None):
    """读取附件测深网格：x(海里,由西向东), y(海里,由南向北), Z(深度,米)。
    默认定位到 2023B/附件.xlsx（本脚本上一级），可在任意目录运行。"""
    if path is None:
        path = DATA_PATH
    df = pd.read_excel(path, header=None)
    x = df.iloc[1, 2:203].values.astype(float)
    y = df.iloc[2:253, 1].values.astype(float)
    Z = df.iloc[2:253, 2:203].values.astype(float)
    return x, y, Z


def x_gradient(Z, dx_nm=0.02):
    """东西向深度梯度 dD/dx (米/米)，中心差分，边界单侧差分。"""
    dx = dx_nm * NM
    ny, nx = Z.shape
    g = np.zeros_like(Z)
    g[:, 1:-1] = (Z[:, 2:] - Z[:, :-2]) / (2 * dx)
    g[:, 0] = (Z[:, 1] - Z[:, 0]) / dx
    g[:, -1] = (Z[:, -1] - Z[:, -2]) / dx
    return g


def make_interp(x, y, Z):
    """构建连续水深场与东西向梯度场（双线性插值，穿过全部测深点）。
    返回 (fD, fg)：fD((y,x)) 求任意点水深、fg((y,x)) 求局部横向坡度。"""
    g = x_gradient(Z)
    fD = RegularGridInterpolator((y, x), Z, method="linear", bounds_error=False, fill_value=None)
    fg = RegularGridInterpolator((y, x), g, method="linear", bounds_error=False, fill_value=None)
    return fD, fg


def profile(fD, fg, y_nm, x_m):
    """测线位置 x_m(米) 处、各 y 网格点的 (D, g, wE, wW)，单位米。"""
    pts = np.stack([y_nm, np.full_like(y_nm, x_m / NM)], axis=-1)   # (ny,2)
    D = fD(pts)
    g = fg(pts)
    wE = D * K / (1.0 - g * K)     # 东侧(下坡)半宽
    wW = D * K / (1.0 + g * K)     # 西侧(上坡)半宽
    return D, g, wE, wW


def half_widths(D, g):
    """给定单条测线上各 y 的水深 D 与横向坡度 g，返回东/西侧半宽(米)。"""
    wE = D * K / (1.0 - g * K)
    wW = D * K / (1.0 + g * K)
    return wE, wW


def greedy_lines(x, y, Z, mode="coverage", overlap_max=0.20):
    """离散版贪心：测线限制在原始网格列上。返回测线所在网格列索引数组。

    mode="coverage" : 零漏测贪心，间距 d = min_y(wE_prev + wW)（重叠率不受限）。
    mode="overlap"  : 重叠率恒 <= overlap_max，间距取最小可行值（覆盖最大化，浅水漏测）。
    """
    nx = len(x)
    Xm = x * NM                          # 测线位置(米)
    g = x_gradient(Z)
    x_east_m = X_EAST * NM

    # ---- 首条测线：贴西边界。西侧半宽刚好盖住 x=0，即 Xm[ix] <= min_y wW ----
    ix1 = None
    for ix in range(nx):
        _, wW = half_widths(Z[:, ix], g[:, ix])
        if Xm[ix] <= wW.min():
            ix1 = ix
    assert ix1 is not None, "首条测线定位失败"
    lines = [ix1]

    while True:
        ix_prev = lines[-1]
        wE_prev, _ = half_widths(Z[:, ix_prev], g[:, ix_prev])
        if (Xm[ix_prev] + wE_prev).min() >= x_east_m:   # 东边界已覆盖
            break
        best = None
        for ix in range(ix_prev + 1, nx):
            wE_b, wW_b = half_widths(Z[:, ix], g[:, ix])
            W_b = wE_b + wW_b
            d = Xm[ix] - Xm[ix_prev]
            if mode == "coverage":
                # 不漏测条件：新条带西缘 <= 上一条带东缘，对每个 y 都成立
                if np.all(d <= wE_prev + wW_b):
                    best = ix
                else:
                    break
            else:  # mode == "overlap"
                # 相邻重叠率 <= overlap_max：η = (wE_prev+wW_b-d)/W_b
                eta = (wE_prev + wW_b - d) / W_b
                if eta.max() <= overlap_max + 1e-9:
                    best = ix
                    break                 # 取最小可行间距 -> 覆盖最大化
        if best is None:
            if mode == "overlap":
                # 域内不存在满足 η<=overlap_max 的下一线（东南深水区条带宽、间距需求超域宽）。
                # 布一条恰好盖住东边界的收尾线后停止；它与前一条实际是漏测(η<0)，不违反约束。
                for ix in range(ix_prev + 1, nx):
                    wE_b, _ = half_widths(Z[:, ix], g[:, ix])
                    if (Xm[ix] + wE_b).min() >= x_east_m:
                        best = ix
                        break
                if best is None:
                    best = nx - 1
                lines.append(best)
                break
            best = ix_prev + 1          # coverage 模式兜底(平滑地形不会触发)
        lines.append(best)

    return np.array(lines)


def greedy_cont(x, y, Z, mode="coverage", overlap_max=0.20):
    """连续版贪心：测线可放在任意东西向位置（基于双线性插值的连续水深场）。
    返回测线位置数组(米)。规则与离散版一致，只是间距判定在连续场上进行。"""
    fD, fg = make_interp(x, y, Z)
    x_west_m, x_east_m = X_WEST * NM, X_EAST * NM

    def prof(xm):
        return profile(fD, fg, y, xm)

    # ---- 首条：贴西界，二分求 x = min_y wW(x) 的根 ----
    def h(xm):
        _, _, _, wW = prof(xm)
        return xm - wW.min()
    lo, hi = x_west_m, x_east_m
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if h(mid) <= 0:
            lo = mid
        else:
            hi = mid
    lines = [lo]

    while True:
        x_prev = lines[-1]
        _, _, wE_prev, _ = prof(x_prev)
        if (x_prev + wE_prev).min() >= x_east_m:        # 东边界已覆盖
            break

        def feasible(xm):
            _, _, wE_b, wW_b = prof(xm)
            d = xm - x_prev
            if mode == "coverage":
                return np.all(d <= wE_prev + wW_b)      # 不漏测（随 x 单调递减）
            W_b = wE_b + wW_b
            eta = (wE_prev + wW_b - d) / W_b
            return eta.max() <= overlap_max + 1e-9      # 重叠约束（随 x 单调递增）

        if mode == "coverage":
            # 求"不漏测"的最大 x：lo 可行、hi 不可行
            if feasible(x_east_m):
                x_next = x_east_m
            else:
                lo2, hi2 = x_prev, x_east_m
                for _ in range(80):
                    mid = 0.5 * (lo2 + hi2)
                    if feasible(mid):
                        lo2 = mid
                    else:
                        hi2 = mid
                x_next = lo2
        else:
            if feasible(x_east_m):
                # 求"eta<=overlap_max"的最小 x：lo 不可行、hi 可行
                lo2, hi2 = x_prev, x_east_m
                for _ in range(80):
                    mid = 0.5 * (lo2 + hi2)
                    if feasible(mid):
                        hi2 = mid
                    else:
                        lo2 = mid
                x_next = hi2
            else:
                # 域内无法满足重叠约束：布一条恰好盖住东边界的收尾线后停止
                def cov(xm):
                    _, _, wE_b, _ = prof(xm)
                    return (xm + wE_b).min() >= x_east_m
                lo2, hi2 = x_prev, x_east_m
                for _ in range(80):
                    mid = 0.5 * (lo2 + hi2)
                    if cov(mid):
                        hi2 = mid
                    else:
                        lo2 = mid
                lines.append(hi2)
                break
        lines.append(x_next)

    return np.array(lines)


def greedy_lambda(x, y, Z, lam, overlap_max=0.20):
    """λ-加权间距贪心：连续测线位置(米)，间距 d(λ) = d_min + λ·(d_max - d_min)。

    对相邻条带对(prev→new)：
        d_min = min_y(wE_prev + wW_new)                      (全覆盖边界，λ=0→基线1)
        d_max = max_y(wE_prev + wW_new - overlap_max*W_new)  (重叠率边界，λ=1→基线2)
    扫描 λ∈[0,1] 即在"零漏测"与"重叠率≤20%"两个极端之间连续插值，构成权衡解族。

    末条测线总是补一条恰好盖住东边界的收尾线（覆盖优先，尽量覆盖整片海域）。
    """
    fD, fg = make_interp(x, y, Z)
    x_west_m, x_east_m = X_WEST * NM, X_EAST * NM

    def prof(xm):
        return profile(fD, fg, y, xm)

    # ---- 首条：贴西界，二分求 x = min_y wW(x) 的根 ----
    def h(xm):
        _, _, _, wW = prof(xm)
        return xm - wW.min()
    lo, hi = x_west_m, x_east_m
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if h(mid) <= 0:
            lo = mid
        else:
            hi = mid
    lines = [lo]

    # ---- 自西向东逐条推进 ----
    while True:
        x_prev = lines[-1]
        _, _, wE_prev, _ = prof(x_prev)
        if (x_prev + wE_prev).min() >= x_east_m:          # 东边界已覆盖
            break
        # 固定点迭代：x_new = x_prev + d(λ, x_new)
        x_new = x_prev + 200.0
        for _ in range(60):
            _, _, wE_b, wW_b = prof(x_new)
            W_b = wE_b + wW_b
            s = wE_prev + wW_b
            d_min = s.min()
            d_max = (s - overlap_max * W_b).max()
            d = d_min + lam * (d_max - d_min)
            xn2 = x_prev + d
            if abs(xn2 - x_new) < 1e-4:
                x_new = xn2
                break
            x_new = 0.5 * x_new + 0.5 * xn2              # 欠松弛，保证收敛
        x_new = min(x_new, x_east_m)
        if x_new <= x_prev + 1e-3:                        # 无法前进则停
            break
        lines.append(x_new)

    # ---- 补收尾线：确保末条盖住东边界 ----
    _, _, wE_last, _ = prof(lines[-1])
    if (lines[-1] + wE_last).min() < x_east_m:
        def cov(xm):
            _, _, wE_b, _ = prof(xm)
            return (xm + wE_b).min() >= x_east_m
        lo2, hi2 = lines[-1], x_east_m
        for _ in range(80):
            mid = 0.5 * (lo2 + hi2)
            if cov(mid):
                hi2 = mid
            else:
                lo2 = mid
        lines.append(hi2)

    return np.array(lines)


def compute_metrics(x, y, Z, pos_m):
    """计算三项指标。pos_m：测线位置(米)，可为离散列位置或连续位置。
    在网格 y 上评估宽度，漏测/重叠率仍在原始网格口径上判定。"""
    nx, ny = len(x), len(Z)
    Xg = x * NM
    pos = np.sort(pos_m)
    n = len(pos)
    L_total_m = n * Y_NORTH * NM
    fD, fg = make_interp(x, y, Z)
    widths = [profile(fD, fg, y, xl) for xl in pos]     # 各线 (D,g,wE,wW)

    # ---- 指标2：漏测面积（原始网格单元覆盖判定） ----
    covered = np.zeros((ny, nx), dtype=bool)
    for xl, (_, _, wE, wW) in zip(pos, widths):
        lo = xl - wW
        hi = xl + wE
        covered |= (Xg[None, :] >= lo[:, None]) & (Xg[None, :] <= hi[:, None])
    leakage_pct = (1.0 - covered.mean()) * 100.0

    # ---- 指标3：重叠率 >20% 部分的总长度 ----
    overlap20_len_m = 0.0
    bad_pairs = []
    for k in range(n - 1):
        xa, xb = pos[k], pos[k + 1]
        wE_a = widths[k][2]
        wE_b, wW_b = widths[k + 1][2], widths[k + 1][3]
        W_b = wE_b + wW_b
        overlap = xa + wE_a - (xb - wW_b)               # 重叠宽度(米)
        rate = overlap / W_b                            # 重叠率(分母=当前条带宽)
        frac_bad = float((rate > 0.20).mean())          # η>20% 的 y 占比
        overlap20_len_m += frac_bad * Y_NORTH * NM
        bad_pairs.append((frac_bad, rate.max()))

    return dict(
        n=n,
        L_total_m=L_total_m,
        L_total_nm=n * Y_NORTH,
        leakage_pct=leakage_pct,
        overlap20_len_m=overlap20_len_m,
        overlap20_len_nm=overlap20_len_m / NM,
        bad_pairs=bad_pairs,
    )


if __name__ == "__main__":
    x, y, Z = load_data()

    rows = []
    for mode, label in [("coverage", "基线1-零漏测"), ("overlap", "基线2-重叠率≤20%")]:
        for tag, pos in [
            ("连续(插值)", greedy_cont(x, y, Z, mode=mode)),
            ("离散(网格列)", x[greedy_lines(x, y, Z, mode=mode)] * NM),
        ]:
            m = compute_metrics(x, y, Z, pos)
            rows.append({
                "方案": label,
                "版本": tag,
                "测线条数": m["n"],
                "总长/海里": round(m["L_total_nm"], 2),
                "总长/km": round(m["L_total_m"] / 1000, 2),
                "漏测面积/%": round(m["leakage_pct"], 3),
                "重叠率>20%长度/海里": round(m["overlap20_len_nm"], 2),
            })
            print(f"[{label} {tag}] n={m['n']:3d}  L={m['L_total_nm']:7.2f}海里  "
                  f"漏测={m['leakage_pct']:7.3f}%  重叠>20%={m['overlap20_len_nm']:7.2f}海里")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(_BASE, "q4_baselines.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")   # utf-8-sig 保证 Excel 打开不乱码
    print(f"\n对比表已写入 {csv_path}")
    print(df.to_string(index=False))
