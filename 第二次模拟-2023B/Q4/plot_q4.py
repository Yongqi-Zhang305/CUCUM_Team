# -*- coding: utf-8 -*-
"""
问题 4 两种基线方案示意图（连续版：双线性插值 + 连续测线位置）
- 背景：真实水深热力图（南北 5 海里 × 东西 4 海里）
- 覆盖条带（半透明）、相邻重叠区（绿=<=20%，红=>20%）、测线（红）
- 基线2 额外标出漏测网格（黑色斜纹）
生成 coverage_layout.png 与 overlap_layout.png 两张图。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

from q4 import load_data, greedy_cont, compute_metrics, make_interp, profile, NM

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def covered_mask(x, y, Z, pos_m, fD, fg):
    """逐网格单元是否被任一�条带覆盖（用连续场宽度判定）。"""
    ny, nx = Z.shape
    Xg = x * NM
    covered = np.zeros((ny, nx), dtype=bool)
    for xm in pos_m:
        _, _, wE, wW = profile(fD, fg, y, xm)
        covered |= (Xg[None, :] >= (xm - wW)[:, None]) & (Xg[None, :] <= (xm + wE)[:, None])
    return covered


def plot_mode(mode, label, fname, x, y, Z, inset_zoom=None):
    pos_m = greedy_cont(x, y, Z, mode=mode)               # 测线位置(米)
    m = compute_metrics(x, y, Z, pos_m)
    fD, fg = make_interp(x, y, Z)
    pos_nm = pos_m / NM                                   # 测线位置(海里)
    wE = np.array([profile(fD, fg, y, xm)[2] for xm in pos_m]) / NM   # (n,ny) 海里
    wW = np.array([profile(fD, fg, y, xm)[3] for xm in pos_m]) / NM
    Dmean = np.array([profile(fD, fg, y, xm)[0].mean() for xm in pos_m])   # 各测线平均水深

    fig, ax = plt.subplots(figsize=(8.5, 10.5))
    ax.imshow(Z, origin="lower", aspect="equal", cmap="viridis", alpha=0.85,
              extent=[x.min(), x.max(), y.min(), y.max()], interpolation="nearest")

    cmap = plt.get_cmap("Blues")
    norm = Normalize(vmin=0, vmax=200)
    for i in range(len(pos_nm)):
        ax.fill_betweenx(y, pos_nm[i] - wW[i], pos_nm[i] + wE[i],
                         color=cmap(norm(Dmean[i])), alpha=0.35, lw=0, zorder=2)

    # 相邻重叠区：>20% 红色斜纹，其余(<=20%) 绿色斜纹
    for i in range(len(pos_nm) - 1):
        ov = pos_nm[i] + wE[i] - (pos_nm[i + 1] - wW[i + 1])     # 重叠宽度(海里)
        Wb = wE[i + 1] + wW[i + 1]
        rate = np.divide(ov, Wb, out=np.full_like(ov, np.nan), where=Wb > 0)
        sub_ok = ov > 0
        sub_bad = sub_ok & (rate > 0.20)
        if sub_ok.any():
            ax.fill_betweenx(y[sub_ok], (pos_nm[i + 1] - wW[i + 1])[sub_ok],
                             (pos_nm[i] + wE[i])[sub_ok],
                             facecolor="none", edgecolor="darkgreen", hatch="///", lw=0, alpha=0.5, zorder=3)
        if sub_bad.any():
            ax.fill_betweenx(y[sub_bad], (pos_nm[i + 1] - wW[i + 1])[sub_bad],
                             (pos_nm[i] + wE[i])[sub_bad],
                             facecolor="none", edgecolor="crimson", hatch="///", lw=0, alpha=0.5, zorder=3)

    # 测线
    ax.vlines(pos_nm, y.min(), y.max(), color="red", lw=0.9, zorder=4)

    # 漏测区（基线2）：黑色斜纹
    if mode == "overlap":
        cov = covered_mask(x, y, Z, pos_m, fD, fg)
        leak = (~cov).astype(float)
        cs = ax.contourf(x, y, leak, levels=[0.5, 1.5], colors="none", hatches=["xx"])
        cs.set_edgecolor("k")
        cs.set_linewidth(0.6)

    ax.axvline(0, color="k", lw=1.5); ax.axvline(4, color="k", lw=1.5)
    ax.axhline(0, color="k", lw=1.5); ax.axhline(5, color="k", lw=1.5)
    ax.set_xlim(-0.05, 4.05); ax.set_ylim(-0.05, 5.05)
    ax.set_xlabel("东西向坐标 / 海里（西 → 东）")
    ax.set_ylabel("南北向坐标 / 海里（南 → 北）")
    ax.set_title(f"问题 4 · {label}（连续版）\n"
                 f"{m['n']} 条测线 · 总长 {m['L_total_nm']:.1f} 海里 · 漏测 {m['leakage_pct']:.2f}% · "
                 f"重叠率>20% 长 {m['overlap20_len_nm']:.1f} 海里", fontsize=11)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("海水深度 D / m")

    if inset_zoom is not None:
        x_zoom = (inset_zoom[0], inset_zoom[1])
        y_zoom = (inset_zoom[2], inset_zoom[3])
        axins = inset_axes(ax, width="34%", height="30%", loc="lower right",
                           bbox_to_anchor=(0.005, 0.015, 1, 1), bbox_transform=ax.transAxes)
        axins.set_xlim(*x_zoom); axins.set_ylim(*y_zoom)
        axins.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                     extent=[x.min(), x.max(), y.min(), y.max()], alpha=0.85, interpolation="nearest")
        for i in range(len(pos_nm)):
            if x_zoom[0] <= pos_nm[i] <= x_zoom[1]:
                axins.fill_betweenx(y, pos_nm[i] - wW[i], pos_nm[i] + wE[i],
                                    color=cmap(norm(Dmean[i])), alpha=0.35, lw=0)
        axins.vlines(pos_nm[(pos_nm >= x_zoom[0]) & (pos_nm <= x_zoom[1])],
                     y_zoom[0], y_zoom[1], color="red", lw=1.0)
        axins.set_aspect("auto")
        axins.set_title("西侧浅滩区放大", fontsize=8)
        mark_inset(ax, axins, loc1=1, loc2=2, fc="none", ec="0.4")

    plt.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {fname} | {label}: {m['n']} 条, {m['L_total_nm']:.1f} 海里, "
          f"漏测 {m['leakage_pct']:.2f}%, 重叠>20% {m['overlap20_len_nm']:.1f} 海里")


if __name__ == "__main__":
    x, y, Z = load_data()
    plot_mode("coverage", "基线1：零漏测贪心", "coverage_layout.png", x, y, Z,
              inset_zoom=(0.05, 1.05, 0.30, 0.80))
    plot_mode("overlap", "基线2：重叠率<=20%控制", "overlap_layout.png", x, y, Z,
              inset_zoom=(0.05, 1.05, 0.30, 0.80))
