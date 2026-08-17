# -*- coding: utf-8 -*-
"""
绘制附件.xlsx 海水深度数据的热力图
数据为单波束测深网格：横向(x) 0~4 海里（由西向东），纵向(y) 0~5 海里（由南向北），深度单位米。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ---------- 1. 中文显示设置（Windows 下用 SimHei / Microsoft YaHei） ----------
rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False   # 正常显示负号

# ---------- 2. 读取数据 ----------
df = pd.read_excel("附件.xlsx", header=None)

# 附件结构：
#   第 1 行(index=1) 第 2 列起为横向坐标 x；第 2 行起第 2 列(index=1)为纵向坐标 y；
#   深度网格 Z 位于行 2:253、列 2:203。
x = df.iloc[1, 2:203].values.astype(float)   # 横向坐标（西->东），海里
y = df.iloc[2:253, 1].values.astype(float)   # 纵向坐标（南->北），海里
Z = df.iloc[2:253, 2:203].values.astype(float)  # 海水深度，米

# ---------- 3. 绘图 ----------
fig, ax = plt.subplots(figsize=(10, 8))

# origin='lower' 使 y 轴自下而上递增（南->北）；extent 使坐标轴对应真实海里值
im = ax.imshow(
    Z,
    origin="lower",
    aspect="equal",                         # 保持纵横比例 1:1
    cmap="viridis",                         # 可换 'jet' / 'RdYlBu_r' 等
    extent=[x.min(), x.max(), y.min(), y.max()],
    interpolation="nearest",
)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("海水深度 / m")

ax.set_xlabel("横向坐标 x / 海里（由西向东）")
ax.set_ylabel("纵向坐标 y / 海里（由南向北）")
ax.set_title("海水深度测深数据热力图")

# 可选：叠加等深线
# CS = ax.contour(x, y, Z, levels=10, colors="w", linewidths=0.5, alpha=0.6)
# ax.clabel(CS, inline=True, fontsize=7, fmt="%.0f")

plt.tight_layout()
plt.savefig("depth_heatmap.png", dpi=150)
plt.show()
