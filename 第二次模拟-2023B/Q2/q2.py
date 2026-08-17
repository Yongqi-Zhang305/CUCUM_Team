# -*- coding: utf-8 -*-
"""
2023 国赛 B 题 —— 问题 2：测线方向与坡面法向水平投影成 beta 角时的覆盖宽度

三维几何模型
------------
海底为均匀斜坡，坡度 alpha（即梯度方向上的坡角）。设水平面内：
  - 坡面法向在水平面的投影 = 上坡方向（与梯度方向相反）；
  - beta = 测线(船航行)方向 与 该上坡方向 的夹角。

多波束的波束扇面位于"垂直于测线"的竖直平面内，因此覆盖宽度只由两个量决定：
  1) 该竖直平面内的有效坡度 alpha_eff（海底梯度在垂直测线方向上的分量）；
  2) 测船正下方(天底点)处的水深 D（随测船沿测线的位置变化）。

（一）有效坡度
    海底梯度(水平面内)大小为 tan(alpha)，方向为下坡。
    它在"垂直测线方向"上的投影 = tan(alpha) * sin(beta)，即
        tan(alpha_eff) = tan(alpha) * sin(beta)
    特例：beta=0    -> sin0=0   -> alpha_eff=0（沿坡向布测线，横剖面是平的，覆盖最窄）
          beta=90°  -> sin90=1  -> alpha_eff=alpha（沿等高线布测线，横剖面满坡度，同问题1）

（二）测线水深
    海底梯度沿"测线方向"的投影 = tan(alpha) * cos(beta)。
    测船沿测线离开中心点距离 x(米) 时，水深(约定 +x 方向为上坡，变浅)：
        D = D0 - x * tan(alpha) * cos(beta)
    特例：beta=0    -> cos0=1   -> 沿测线水深变化最快
          beta=90°  -> cos90=0  -> 沿等高线走，水深恒为 D0

（三）覆盖宽度（复用问题1的斜坡公式，把 alpha 换成 alpha_eff）
    半开角 phi = theta/2 = 60°。水平覆盖宽度：
        W = D * tan(phi) * [ 1/(1 - tan(phi)*tan(alpha_eff))
                            + 1/(1 + tan(phi)*tan(alpha_eff)) ]
    即  W = D * tan(phi) * [ 1/(1 - tan(phi)*tan(alpha)*sin(beta))
                            + 1/(1 + tan(phi)*tan(alpha)*sin(beta)) ]
    （beta=0 退化为平坦公式 W = 2*D*tan(phi)；beta=90° 退化为问题1公式。）

单位：表中距离为海里，1 海里 = 1852 米，需换算成米再代入水深公式。

口径约定（与 Q1/Q3/Q4 全题统一）：W 取【水平投影】覆盖宽度（无重叠率，不涉及间距 d）。
"""
import os
import numpy as np
import openpyxl

# 结果文件位于本脚本上一级目录(2023B/result2.xlsx)，用脚本绝对位置定位
_BASE = os.path.dirname(os.path.abspath(__file__))
RESULT2 = os.path.join(_BASE, "..", "result2.xlsx")

# ===================== 题目给定参数 =====================
theta_deg = 120.0    # 换能器开角 / °
alpha_deg = 1.5      # 海底坡度 / °
D0 = 120.0           # 海域中心点水深 / m
NM = 1852.0          # 1 海里 = 1852 米

betas_deg = np.array([0, 45, 90, 135, 180, 225, 270, 315])        # 测线方向夹角/°
dists_nm  = np.array([0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1])       # 距中心点距离/海里

# ===================== 角度换算 =====================
alpha = np.radians(alpha_deg)
phi   = np.radians(theta_deg) / 2.0              # 半开角 = 60°
beta  = np.radians(betas_deg)                    # (8,)
x_m   = dists_nm * NM                            # 距离换算为米 (8,)

# ===================== 1. 测线水深 D(beta, x) =====================
# D = D0 - x * tan(alpha) * cos(beta)   （广播：(8,1) 减 (1,8) -> (8,8)）
D = D0 - x_m * np.tan(alpha) * np.cos(beta)[:, None]      # (8,8)

# ===================== 2. 有效坡度 tan(alpha_eff) = tan(alpha)*sin(beta) =====================
tan_alpha_eff = np.tan(alpha) * np.sin(beta)               # (8,)

# ===================== 3. 覆盖宽度 W(beta, x) =====================
k = np.tan(phi)                                           # tan(半开角)
W = D * k * (1.0 / (1.0 - k * tan_alpha_eff[:, None])
             + 1.0 / (1.0 + k * tan_alpha_eff[:, None]))  # (8,8)

# ===================== 打印结果 =====================
print("覆盖宽度 W / m   （行=beta，列=距离/海里）")
print("距离/海里:", dists_nm)
for i, b in enumerate(betas_deg):
    print(f"beta={b:>3d}° :", np.round(W[i], 2))

# ===================== 写入 result2.xlsx =====================
# 模板结构：
#   第1行: 覆盖宽度/m | (空) | 测量船距海域中心点处的距离/海里 | ...
#   第2行: (空) | (空) | 0 0.3 0.6 ... 2.1
#   第3~10行: 测线方向夹角/° | beta | 8个覆盖宽度值
#   -> 覆盖宽度数据区：openpyxl 第3~10行、第3~10列(8x8)
wb = openpyxl.load_workbook(RESULT2)
ws = wb["Sheet1"]

for i in range(len(betas_deg)):                 # i -> 行(第3行起)
    ws.cell(row=3 + i, column=2, value=int(betas_deg[i]))   # beta 值(第2列)
    for j in range(len(dists_nm)):              # j -> 列(第3列起)
        ws.cell(row=3 + i, column=3 + j, value=float(np.round(W[i, j], 2)))

wb.save(RESULT2)
print("\n结果已写入 result2.xlsx")
