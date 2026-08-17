# -*- coding: utf-8 -*-
"""
问题 3 测线布置示意图
- 海域矩形（南北 2 海里 × 东西 4 海里）
- 34 条南北向测线及其覆盖条带（按水深着色：西深东浅）
- 相邻条带重叠区（红色斜线标注）
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

# ---------- 参数（与 q3.py 一致） ----------
NM = 1852.0
theta_deg, alpha_deg, D0 = 120.0, 1.5, 110.0
alpha = np.radians(alpha_deg)
phi = np.radians(theta_deg) / 2.0
k = np.tan(phi); t = np.tan(alpha); p = k * t
b = lambda D: D * k / (1 - p)          # 西侧半宽(深侧)
a = lambda D: D * k / (1 + p)          # 东侧半宽(浅侧)

x_west, x_east = -2 * NM, +2 * NM      # 东西界(m)
eta_target = 0.10

# ---------- 重新生成 34 条测线 ----------
D_1 = (D0 / t - x_west) / (1 / t + k / (1 - p))
r = (1 / t - k / (1 + p)) / (k / (1 - p) + 1 / t - eta_target * k * (1 / (1 + p) + 1 / (1 - p)))
Ds = [D_1]
while (D0 - Ds[-1]) / t + a(Ds[-1]) < x_east:
    Ds.append(Ds[-1] * r)
n = len(Ds)
xs = np.array([(D0 - D) / t for D in Ds]) / NM      # 位置(海里)
bs = np.array([b(D) for D in Ds]) / NM              # 西半宽(海里)
as_ = np.array([a(D) for D in Ds]) / NM             # 东半宽(海里)
Darr = np.array(Ds)

# ---------- 绘图 ----------
fig, ax = plt.subplots(figsize=(15, 5))

# 海域背景
ax.add_patch(Rectangle((x_west / NM, -1), 4, 2, facecolor="#eaf2f8", edgecolor="k", lw=1.4, zorder=1))

# 覆盖条带（按水深着色）
norm = Normalize(vmin=0, vmax=200)
cmap = plt.get_cmap("Blues")
for i in range(n):
    xl = xs[i] - bs[i]                    # 条带西缘
    xr = xs[i] + as_[i]                   # 条带东缘
    ax.fill_betweenx([-1, 1], xl, xr, color=cmap(norm(Darr[i])), alpha=0.55, lw=0, zorder=2)

# 重叠区（红色斜线）
for i in range(1, n):
    ov_l = xs[i] - bs[i]                  # 重叠区左界 = 当前条西缘
    ov_r = xs[i-1] + as_[i-1]             # 重叠区右界 = 前一条东缘
    if ov_r > ov_l:                       # 存在重叠才画
        ax.fill_betweenx([-1, 1], ov_l, ov_r, facecolor="none",
                         edgecolor="crimson", hatch="///", lw=0, alpha=0.35, zorder=3)

# 测线
ax.vlines(xs, -1, 1, color="red", lw=1.0, zorder=4)

# 坐标与标注
ax.set_xlim(-2.1, 2.1); ax.set_ylim(-1.15, 1.15)
ax.set_xlabel("东西向坐标 / 海里（西 → 东）")
ax.set_ylabel("南北向坐标 / 海里")
ax.set_title(f"问题 3 测线布置示意图（共 {n} 条，总长 {n*2:.0f} 海里，重叠率 10%）")
ax.set_aspect("equal")

ax.text(-1.9, 1.05, "西（深）", ha="center", fontsize=11, color="#0b3d91")
ax.text(1.9, 1.05, "东（浅）", ha="center", fontsize=11, color="#c0392b")
ax.text(2.02, 0, "北", va="center", fontsize=11)
ax.text(-2.02, 0, "南", va="center", fontsize=11)

# 颜色条（水深）
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
cb.set_label("海水深度 D / m")

# 东部密集区放大插图
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
axins = inset_axes(ax, width="32%", height="55%", loc="lower right",
                   bbox_to_anchor=(0, 0.02, 1, 1), bbox_transform=ax.transAxes)
x_zoom = [1.62, 2.01]                       # 放大 x 范围(海里)
axins.set_xlim(*x_zoom); axins.set_ylim(-1, 1)
for i in range(n):
    if x_zoom[0] <= xs[i] <= x_zoom[1]:
        axins.fill_betweenx([-1, 1], xs[i]-bs[i], xs[i]+as_[i], color=cmap(norm(Darr[i])), alpha=0.55, lw=0)
for i in range(1, n):
    ov_l = xs[i] - bs[i]; ov_r = xs[i-1] + as_[i-1]
    if x_zoom[0] <= xs[i] <= x_zoom[1] and ov_r > ov_l:
        axins.fill_betweenx([-1, 1], ov_l, ov_r, facecolor="none", edgecolor="crimson", hatch="///", lw=0, alpha=0.35)
axins.vlines(xs[(xs >= x_zoom[0]) & (xs <= x_zoom[1])], -1, 1, color="red", lw=1.0)
axins.set_aspect("equal")
axins.set_title("东侧浅水区放大（测线密集）", fontsize=9)
mark_inset(ax, axins, loc1=1, loc2=2, fc="none", ec="0.4")

plt.tight_layout()
plt.savefig("layout.png", dpi=130)
print("已保存 layout.png")
