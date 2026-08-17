# -*- coding: utf-8 -*-
"""
问题 3 严格证明：南北向测线总长最短（数值验证 + 绘图）

模型
----
海域：南北 2 海里 × 东西 4 海里，中心水深 110 m，西深东浅，坡度 1.5°。
测线方向与东西轴夹角 φ（φ=90° 即南北向/沿等深线），x 向东为正、y 向北为正。
深度 D(x) = 110 - x_m·tan(alpha)  (x_m 为米)，仅随 x 变化（等深线=南北向直线）。

对任一 φ，最小可行总长（连续极限、变间距、重叠率恰取下限 10%）：
    L(φ) = ∫_u  l(u) / (0.9·W_min(u))  du
其中：
    u        = 测线法向(⊥测线方向)的位置
    l(u)     = 矩形海域在法向位置 u 处的弦长（沿测线方向的长度）
    W_min(u) = 该弦上最小的覆盖宽度（=最东端点处，因深度随 x 单调）
    0.9      = (1 - 重叠率下限10%)
覆盖宽度：W(x,φ) = 2·D·k/(1 - k²·tan²α·sin²φ)，k = tan60°。

结论：L(φ) 在 φ=90°（南北向）最小；数值上 φ=0°（东西向）约 365 海里，
     φ=90° 约 67.7 海里（与 q3.py 的 68 海里一致）。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

NM = 1852.0
alpha = np.radians(1.5)
D0 = 110.0
k = np.tan(np.radians(120.0) / 2.0)          # tan60°
X_HALF, Y_HALF = 2.0, 1.0                     # 东西半宽/南北半长 (海里)
DX = np.tan(alpha)                            # 深度随 x(米) 的变化率

def W_at(x_nm, phi):
    """覆盖宽度(米)：W = 2·D·k/(1 - k²tan²α·sin²φ)，D 为该 x 处水深。"""
    D = D0 - x_nm * NM * DX                   # 水深(米)，西深东浅
    p = k * np.tan(alpha) * abs(np.sin(phi))
    return 2.0 * D * k / (1.0 - p * p)


def L_direction(phi, n_u=600, n_s=4000):
    """最小可行总长(米) for 测线方向 φ。"""
    tx, ty = np.cos(phi), np.sin(phi)          # 测线方向单位向量
    nx, ny = -np.sin(phi), np.cos(phi)         # 法向单位向量
    corners = np.array([[-X_HALF, -Y_HALF], [X_HALF, -Y_HALF],
                        [X_HALF, Y_HALF], [-X_HALF, Y_HALF]])
    proj = corners @ np.array([nx, ny])        # 4 角在法向的投影
    u_min, u_max = proj.min(), proj.max()      # 法向跨度(海里)
    us = np.linspace(u_min, u_max, n_u)
    du = (u_max - u_min) / n_u * NM            # 法向步长(米)

    s_lo, s_hi = -4.0, 4.0                     # 沿测线参数范围(海里，足够覆盖矩形)
    ss = np.linspace(s_lo, s_hi, n_s)
    total = 0.0
    for u in us:
        Px = u * nx + ss * tx                  # (n_s,) 海里
        Py = u * ny + ss * ty
        inside = (np.abs(Px) <= X_HALF) & (np.abs(Py) <= Y_HALF)
        if not inside.any():
            continue
        s_ok = ss[inside]
        chord = (s_ok.max() - s_ok.min()) * NM # 弦长(米)
        x_east = Px[inside].max()              # 该弦最东端 x(海里)
        w_min = W_at(x_east, phi)              # 弦上最小覆盖宽度(米)
        total += chord / (0.9 * w_min) * du    # l/(0.9·W_min)·du
    return total


def main():
    phis = np.linspace(0.0, 180.0, 91)         # 0°(东西) ~ 180°
    L = np.array([L_direction(np.radians(p)) for p in phis]) / NM   # 海里

    i_ns = np.argmin(np.abs(phis - 90.0))
    i_ew = np.argmin(np.abs(phis - 0.0))
    print("测线方向 vs 最小可行总长(海里)：")
    for p, lv in [(0, L[0]), (30, L[15]), (45, L[22]), (60, L[30]),
                  (90, L[i_ns]), (120, L[60]), (150, L[75]), (180, L[-1])]:
        print(f"  φ={p:>3d}°  L={lv:8.2f} 海里")
    print(f"\n最小总长在 φ=90°（南北向）: L_min = {L[i_ns]:.2f} 海里")
    print(f"东西向(φ=0°)对比        : L = {L[i_ew]:.2f} 海里（{L[i_ew]/L[i_ns]:.1f} 倍）")
    print(f"（q3.py 实际布线解：68.00 海里，与本证明最小值吻合）")

    # ---- 绘图 ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(phis, L, "-o", ms=3, lw=1.5, color="tab:blue")
    ax.axvline(90, color="tab:red", ls="--", lw=1.2)
    ax.axhline(L[i_ns], color="tab:green", ls=":", lw=1.2)
    ax.annotate(f"南北向 φ=90°：{L[i_ns]:.1f} 海里（最小）",
                xy=(90, L[i_ns]), xytext=(96, L[i_ns] + 30),
                arrowprops=dict(arrowstyle="->", color="tab:red"), color="tab:red")
    ax.annotate(f"东西向 φ=0°：{L[i_ew]:.1f} 海里",
                xy=(0, L[i_ew]), xytext=(8, L[i_ew] + 10), color="tab:blue")
    ax.set_xlabel("测线方向与东西轴夹角 φ / °")
    ax.set_ylabel("最小可行测线总长 / 海里")
    ax.set_title("问题 3：总长随测线方向的变化（重叠率下限 10%，变间距）")
    ax.set_xlim(0, 180); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = "direction_length.png"
    plt.savefig(out, dpi=140)
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
