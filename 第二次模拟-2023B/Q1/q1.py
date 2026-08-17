# -*- coding: utf-8 -*-
"""
2023 国赛 B 题 —— 问题 1：多波束测深覆盖宽度与相邻条带重叠率

模型说明
--------
在“与测线方向垂直”的竖直剖面内（二维），海底是一条与水平面夹角为 alpha 的斜线
（alpha 即坡度），测量船换能器位于海面，多波束换能器开角 theta（关于铅垂线左右对称，
半开角 phi = theta/2）。

1. 海水深度：以中心点(x=0)水深 D0 为基准，约定 x 正方向为上坡(变浅)，
   则 D(x) = D0 - x*tan(alpha)。

2. 覆盖宽度(水平投影)：
   半开角 phi 的波束沿直线打到斜坡海底，联立 波束直线(y=x/tanφ) 与 海底线(y=D-x*tanα)
   得水平半宽：
      下坡侧(深侧) b = D*tanφ / (1 - tanφ*tanα)   # 分母小 -> 半宽大
      上坡侧(浅侧) a = D*tanφ / (1 + tanφ*tanα)   # 分母大 -> 半宽小
   覆盖宽度 W = a + b。
   （平坦海底 α=0 时退化为 W = 2*D*tanφ，与定义一致。）

3. 与前一条测线的重叠率：
   相邻测线水平间距 d=200 m。相邻两条中，前一条(更深)的上坡半宽 a 与当前条(更浅)的
   下坡半宽 b 相接，重叠宽度 = a[前] + b[当前] - d；
   重叠率 η = 重叠宽度 / 当前测线覆盖宽度 W。
   （平坦海底下退化为 η = 1 - d/W，与题给定义一致；η<0 表示漏测。）

口径约定（重要，全题统一）
--------------------------
  * 所有半宽 a、b 与覆盖宽度 W 均取【水平投影】；
  * 测线间距 d 取【水平间距】（测线在海面上的实际布设间距）；
  * 重叠率是水平量的比值，对坡度做不做 cos(alpha) 投影都会在分子分母中约掉，
    因此【d 一律不做 ÷cos(alpha) 投影】（若把 W 定义为海底宽度，则 d 也须同除以
    cos(alpha)，比值不变——本脚本统一用水平投影口径）。
"""
import os
import numpy as np
import openpyxl

# 结果文件位于本脚本上一级目录(2023B/result1.xlsx)，用脚本绝对位置定位，可在任意目录运行
_BASE = os.path.dirname(os.path.abspath(__file__))
RESULT1 = os.path.join(_BASE, "..", "result1.xlsx")

# ===================== 题目给定参数 =====================
X_list = [-800, -600, -400, -200, 0, 200, 400, 600, 800]  # 测线距中心点距离/m
alpha_deg = 1.5    # 海底坡度 / °
theta_deg = 120.0  # 多波束换能器开角 / °
D0 = 70.0          # 海域中心点处海水深度 / m
d = 200.0          # 相邻测线间距 / m

# ===================== 角度换算 =====================
alpha = np.radians(alpha_deg)          # 坡度(弧度)
phi = np.radians(theta_deg) / 2.0      # 半开角 = 60°(弧度)

X = np.array(X_list, dtype=float)

# ===================== 1. 海水深度 =====================
D = D0 - X * np.tan(alpha)

# ===================== 2. 覆盖宽度 =====================
k = np.tan(phi)                        # tan(半开角)
b = D * k / (1 - k * np.tan(alpha))    # 下坡侧(深侧)水平半宽
a = D * k / (1 + k * np.tan(alpha))    # 上坡侧(浅侧)水平半宽
W = a + b                              # 覆盖宽度

# ===================== 3. 与前一条测线的重叠率 =====================
# 重叠宽度：前一条(更深)的上坡半宽 a[:-1] + 当前条(更浅)的下坡半宽 b[1:] - 间距 d
overlap = a[:-1] + b[1:] - d
eta = overlap / W[1:]                  # 重叠率(小数，负数=漏测)
eta_pct = eta * 100.0                  # 重叠率(百分比)

# ---- 口径自检：对坡度做 cos(alpha) 投影前后 η 不变（水平口径 = 海底口径） ----
# 水平口径 η_h = overlap/W；海底口径 = (overlap/cosα)/(W/cosα)，两者严格相等。
ca = np.cos(alpha)
assert np.allclose(eta, (overlap / ca) / (W[1:] / ca), atol=1e-12), "投影不变性校验失败"
eta_proj_mix = (overlap / ca) / W[1:]          # 错误混口径(仅供对比，勿用)
print(f"[口径自检] cosα 投影不变性通过：水平口径 η[0]={eta[0]:.4f} = 海底口径" )
print(f"           若错误地把 d 除以 cosα(混口径) 会得 η[0]={eta_proj_mix[0]:.4f}（差 {abs(eta_proj_mix[0]-eta[0])*100:.2f}pp）")

# ===================== 打印结果 =====================
print("测线距离/m :", X)
print("海水深度/m :", np.round(D, 3))
print("覆盖宽度/m :", np.round(W, 3))
print("重叠宽度/m :", np.round(overlap, 3))
print("重叠率/%   :", np.round(eta_pct, 2))

# ===================== 写入 result1.xlsx =====================
# 表格结构(与模板一致)：
#   第1行: 测线距中心点处的距离/m  -800 ... 800
#   第2行: 海水深度/m               数值...
#   第3行: 覆盖宽度/m               数值...
#   第4行: 与前一条测线的重叠率/%    ——  数值...(共8个)
wb = openpyxl.load_workbook(RESULT1)
ws = wb["Sheet1"]

# 海水深度 -> 第2行，B..J 列(共9个)
for j, val in enumerate(np.round(D, 2)):
    ws.cell(row=2, column=2 + j, value=float(val))

# 覆盖宽度 -> 第3行，B..J 列(共9个)
for j, val in enumerate(np.round(W, 2)):
    ws.cell(row=3, column=2 + j, value=float(val))

# 重叠率 -> 第4行，B列保留"——"，C..J 列写入百分比(共8个)
ws.cell(row=4, column=2, value="——")
for j, val in enumerate(np.round(eta_pct, 2)):
    ws.cell(row=4, column=3 + j, value=float(val))

wb.save(RESULT1)
print("\n结果已写入 result1.xlsx")
