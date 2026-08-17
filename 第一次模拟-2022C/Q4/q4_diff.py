# -*- coding: utf-8 -*-
"""
2022 国赛 C 题 —— 第四问脚本
=======================================
第四问：分析高钾、铅钡两类玻璃的成分差异，并论证 Q3 判别方法的合理性。

做法：
  1. 对每个成分做 Mann-Whitney U 检验（两样本非参数检验，
     不要求正态、适合小样本），p<0.05 = 该成分在两类型间差异显著；
  2. 输出差异分析表：两类型均值、差异倍数、p 值；
  3. 合理性论证：把差异显著成分与 Q3 的 LDA 判别系数对照 ——
     判别依赖的成分恰好是差异显著的成分 → 判别有依据；
  4. 画两类型成分均值对比柱状图。

数据来源：../data_known_artifact.csv（58 个文物）+ ../Q3/q3_lda_coef.csv
运行：python q4_diff.py
输出：
  q4_diff_analysis.csv   成分差异分析表（论文表格）
  q4_lda_crossref.csv    差异检验 × LDA 判别系数对照表（合理性论证）
  q4_mean_comparison.png 两类型成分均值对比柱状图（论文插图）
"""

import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr
from pathlib import Path

# 让 matplotlib 能显示中文
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 11 个成分列（和预处理保持一致）
COMPS = ["SiO2", "K2O", "CaO", "MgO", "Al2O3", "Fe2O3", "CuO",
         "PbO", "BaO", "P2O5", "SrO"]

# ---- 路径设置：以"脚本位置"为准，而不是"运行命令时的文件夹" ----
# 在根目录运行 python Q4/q4_diff.py 也能找到数据
SCRIPT_DIR = Path(__file__).resolve().parent   # 本脚本所在文件夹（Q4/）
ROOT_DIR = SCRIPT_DIR.parent                   # 项目根目录（数据所在）

# 读数据，按类型分成两组
df = pd.read_csv(ROOT_DIR / "data_known_artifact.csv")
gao = df[df["类型"] == "高钾"]
qian = df[df["类型"] == "铅钡"]
print("高钾:", len(gao), "| 铅钡:", len(qian))

# ① 逐成分 Mann-Whitney U 检验 + Spearman 秩相关 + 两类型均值/倍数
#   类型编码成数值：铅钡=1、高钾=0。
#   Spearman ρ 与 MW 检验数学上等价（ρ=1-2U/(n1·n2)），但表达不同：
#   MW 给 p 值（显著性），Spearman 给 ρ（方向与强度）——
#   ρ>0 表示该成分铅钡更高，ρ<0 表示高钾更高。
y_bin = (df["类型"] == "铅钡").astype(int).values

rows = []
for c in COMPS:
    m1, m2 = gao[c].mean(), qian[c].mean()          # 两组均值
    p = mannwhitneyu(gao[c], qian[c]).pvalue        # 差异显著性检验
    rho, p_rho = spearmanr(df[c], y_bin)            # 成分与类型的秩相关
    rows.append({
        "成分": c,
        "高钾均值%": round(m1, 2),
        "铅钡均值%": round(m2, 2),
        "差异倍数": round(max(m1, m2) / min(m1, m2), 1) if min(m1, m2) > 0 else "",
        "Mann-Whitney_p": round(p, 4),
        "Spearman_ρ": round(rho, 2),
        "差异显著?": "是" if p < 0.05 else "否",
    })
diff = pd.DataFrame(rows)
print("\n======== 两类型成分差异分析（Mann-Whitney U 检验） ========")
print(diff.to_string(index=False))
diff.to_csv(SCRIPT_DIR / "q4_diff_analysis.csv", index=False, encoding="utf-8-sig")
n_sig = (diff["差异显著?"] == "是").sum()
print(f"\n差异显著的成分: {n_sig}/{len(COMPS)} 个")

# ② 合理性论证：差异检验 × Q3 的 LDA 判别系数
#    判别贡献大的成分（|LDA系数| 大）应该正好是差异显著的成分
lda = pd.read_csv(ROOT_DIR / "Q3" / "q3_lda_coef.csv")  # 成分, LDA系数（在 Q3 文件夹）
merged = diff.merge(lda, on="成分")
merged["|LDA系数|"] = merged["LDA系数"].abs().round(3)
merged = merged.sort_values("|LDA系数|", ascending=False)
merged.to_csv(SCRIPT_DIR / "q4_lda_crossref.csv", index=False, encoding="utf-8-sig")
print("\n======== 差异检验 × LDA 判别系数对照（按判别贡献排序） ========")
print(merged[["成分", "Mann-Whitney_p", "差异显著?",
              "LDA系数", "|LDA系数|"]].to_string(index=False))

# ③ 两类型成分均值对比柱状图
ax = df.groupby("类型")[COMPS].mean().T.plot(kind="bar", figsize=(12, 5))
plt.title("高钾 vs 铅钡 各成分平均含量对比")
plt.ylabel("平均含量 (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "q4_mean_comparison.png", dpi=150)
print("\n已输出: q4_diff_analysis.csv / q4_lda_crossref.csv / q4_mean_comparison.png")
