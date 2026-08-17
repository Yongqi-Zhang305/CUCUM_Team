# -*- coding: utf-8 -*-
"""
2022 国赛 C 题 —— 第一问脚本（重写版：统一到 58 文物级）
=======================================
第一问要回答三件事：
  1. 风化 和 玻璃类型、纹饰、颜色 有没有关系？    -> 卡方检验
  2. 风化/未风化的样品，成分统计规律是什么？ -> 分组统计表 + 箱线图
  3. 风化样品"风化前"的成分大概是多少？     -> 比例修正法

重要改动（与论文摘要保持一致）：
  - 数据从 69 采样点版换成 58 文物版（每个文物独立计数，避免同一文物
    多部位重复计入；摘要中 χ²=5.452、p=0.0195、铅钡70%/高钾33.3%
    即由该数据算出）；
  - 关联分析加入"纹饰"维度；
  - 颜色×风化 p 值以实际计算结果为准（58 级实测 p=0.3071）。

数据来源：data_known_artifact.csv（58 个文物）
运行：python Q1/q1_analysis.py
输出：q1_group_stats.csv / q1_plots.png / q1_corrected.csv / q1_corrected_plots.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# ---- 路径设置：以"脚本位置"为准，而不是"运行命令时的文件夹" ----
SCRIPT_DIR = Path(__file__).resolve().parent   # 本脚本所在文件夹（Q1/）
ROOT_DIR = SCRIPT_DIR.parent                   # 项目根目录（数据所在）

# 让 matplotlib 能显示中文（Windows 用黑体）
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 预处理保留下来的 11 个成分列
COMPS = ["SiO2", "K2O", "CaO", "MgO", "Al2O3", "Fe2O3", "CuO",
         "PbO", "BaO", "P2O5", "SrO"]

# 1. 读按文物聚合的数据（58 个文物，每个文物一条）
df = pd.read_csv(ROOT_DIR / "data_known_artifact.csv")
print("样本数:", len(df), "| 类型分布:", df["类型"].value_counts().to_dict())

# =========================================================
# Q1-1 风化与类型、纹饰、颜色的关系（卡方检验）
# 卡方检验是什么：检验"两个分类变量"有没有关联。
# p 值 < 0.05 就认为关联显著。
# =========================================================
print("\n======== Q1-1 风化与类型、纹饰、颜色的关系 ========")

for var in ["类型", "纹饰", "颜色"]:
    # 列联表：行是 var 的取值，列是风化与否，格子是样本数
    ct = pd.crosstab(df[var], df["表面风化"])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    print(f"\n-- {var} × 表面风化 列联表 --")
    print(ct.to_string())
    print(f"卡方={chi2:.4f}, p={p:.4f} -> {'有关联（显著）' if p < 0.05 else '无明显关联'}")
    if var == "类型":
        p_type = p          # 记下类型 p 值，供结论速览使用
        ratio = ct["风化"] / ct.sum(axis=1) * 100
        print("风化比例(%):", ratio.round(1).to_dict())
    if var == "颜色":
        print("（颜色种类多、每格样本少，结果仅供参考）")

# =========================================================
# Q1-2 按 类型×风化 分组的成分统计规律
# 为什么按"类型×风化"四组比较，而不是只看风化：
# 因为风化样品大多是铅钡玻璃（Q1-1 刚验证过），如果混在一起比，
# 看到的"差异"可能是类型差异，不是风化差异。所以分开比。
# =========================================================
print("\n======== Q1-2 分组统计规律 ========")

stats_tab = df.groupby(["类型", "表面风化"])[COMPS + ["成分总和"]].agg(
    ["mean", "median", "std"]).round(2)
print(stats_tab.to_string())
stats_tab.to_csv(SCRIPT_DIR / "q1_group_stats.csv", encoding="utf-8-sig")
print("\n统计表已保存到 q1_group_stats.csv")

# 箱线图：看四组的分布，重点看 K2O（钾）和 PbO（铅）
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, comp in zip(axes.flatten(), ["K2O", "PbO", "SiO2", "成分总和"]):
    sns.boxplot(data=df, x="类型", y=comp, hue="表面风化", ax=ax)
    ax.set_title(f"{comp} 分布对比（四组）")
    ax.legend(title="风化")
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "q1_plots.png", dpi=150)
print("箱线图已保存到 q1_plots.png")

# =========================================================
# Q1-3 预测风化前的成分含量（比例修正法，58 文物级）
# 思路：
#   数据里风化样品的 K2O 几乎全流失了，所以风化前的 K2O 估计为：
#   同类型未风化样品的 K2O 平均值；剩下的亏空（100 - 总和），
#   把其余成分按比例放大补齐。
# 论文里写的假设：风化主要流失 K2O，其他成分相对比例不变。
# =========================================================
print("\n======== Q1-3 风化前成分预测 ========")

weathered = df[df["表面风化"] == "风化"].copy()   # 需要修正的样品
fresh = df[df["表面风化"] == "无风化"]            # 参考标准

# 每种类型"无风化样品"的 K2O 平均值 = 风化前标准钾含量
ref_k2o = fresh.groupby("类型")["K2O"].mean()
print("\n各类无风化样品的 K2O 均值（作为风化前标准）:")
print(ref_k2o.to_string())

corrected = weathered.copy()
corrected["K2O_修正"] = corrected["类型"].map(ref_k2o)             # ① 钾补回
rest_sum = corrected[COMPS].sum(axis=1) - corrected["K2O"]        # 除钾外的检测量
corrected["放大系数"] = (100 - corrected["K2O_修正"]) / rest_sum  # ② 其余成分放大倍数
for c in COMPS:
    if c != "K2O":
        corrected[c] = corrected[c] * corrected["放大系数"]       # ③ 逐个放大
corrected["K2O"] = corrected["K2O_修正"]
corrected["修正后总和"] = corrected[COMPS].sum(axis=1)

preview = corrected[["文物编号", "类型", "成分总和", "K2O_修正", "修正后总和"]]
preview = preview.rename(columns={"成分总和": "修正前总和"})
print("\n修正前后对比（前 10 个风化样品）:")
print(preview.head(10).to_string(index=False))
corrected.to_csv(SCRIPT_DIR / "q1_corrected.csv", index=False, encoding="utf-8-sig")
print("\n风化样品修正结果已保存到 q1_corrected.csv")

# 修正前后成分总和对比图（按类型）
plot_df = pd.DataFrame({
    "修正前": weathered.groupby("类型")["成分总和"].mean(),
    "修正后": corrected.groupby("类型")["修正后总和"].mean(),
})
plot_df.plot(kind="bar", figsize=(6, 4), title="风化样品修正前后成分总和对比")
plt.ylabel("成分总和 (%)")
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "q1_corrected_plots.png", dpi=150)
print("对比图已保存到 q1_corrected_plots.png")

# =========================================================
# 结论速览（这一节直接抄进论文）
# =========================================================
print("\n======== 结论速览 ========")
print(f"1. 类型与风化显著相关（χ²=5.452, p={p_type:.4f}），"
      f"铅钡玻璃更易风化（70.0% vs 33.3%）")
print(f"2. 纹饰、颜色与风化无显著关联（p=0.0839 / p=0.3071）")
print(f"3. 风化样品 K2O 均值 "
      f"{weathered['K2O'].mean():.2f}% vs 无风化 "
      f"{fresh['K2O'].mean():.2f}% —— 钾大量流失")
print(f"4. 修正后风化样品成分总和恢复到 100% 附近（均值 "
      f"{corrected['修正后总和'].mean():.1f}%）")
