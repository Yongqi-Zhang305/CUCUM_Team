# -*- coding: utf-8 -*-
"""
2022 国赛 C 题 —— 附件数据预处理脚本
====================================
输入 : 附件.xlsx（表单1 样品信息 / 表单2 已知样品成分 / 表单3 未知样品成分）
输出 :
  data_known_all.csv       按采样点整理的已知样品（69 行，含类型/颜色/风化标签）
  data_known_artifact.csv  按文物编号聚合（多部位取均值，58 行）
  data_unknown.csv         未知样品（8 行）
  data_report.txt          数据质量报告（缺失率/统计量/列联表）

数据处理要点（对应思路框架第五节"常见坑"）：
  1. Excel 空值 = "未检测"（低于检出限），建模时统一填 0；
  2. 缺失率过高的成分列（Na2O/SnO2/SO2）直接删除，避免大量假 0 干扰建模；
  3. 表单2 存在同文物多采样点（如 03部位1/03部位2），提供按文物聚合的版本；
  4. 新增"成分总和"与"亏空量(=100-总和)"两个特征，用于刻画风化流失（Q1 用）。

依赖：pandas / numpy / scipy
运行：python preprocess.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

# ------------------------- 可配置参数 ------------------------- #
INPUT_FILE = "附件.xlsx"
MISS_THRESHOLD = 0.60      # 缺失率超过该值的成分列直接删除
FILL_NA = 0.0              # "未检测" 统一填 0
# ------------------------------------------------------------- #

# 中文成分列名 -> 英文简称（后续建模代码用简称，避免中文列名折腾）
COMP_RENAME = {
    "二氧化硅(SiO2)": "SiO2",
    "氧化钠(Na2O)": "Na2O",
    "氧化钾(K2O)": "K2O",
    "氧化钙(CaO)": "CaO",
    "氧化镁(MgO)": "MgO",
    "氧化铝(Al2O3)": "Al2O3",
    "氧化铁(Fe2O3)": "Fe2O3",
    "氧化铜(CuO)": "CuO",
    "氧化铅(PbO)": "PbO",
    "氧化钡(BaO)": "BaO",
    "五氧化二磷(P2O5)": "P2O5",
    "氧化锶(SrO)": "SrO",
    "氧化锡(SnO2)": "SnO2",
    "二氧化硫(SO2)": "SO2",
}
ALL_COMPS = list(COMP_RENAME.values())  # 14 个成分的英文简称


def load_composition(df, rename=True):
    """把成分表转成纯数值 DataFrame（未检测 -> NaN -> 后续统一填 0）。"""
    df = df.copy()
    if rename:
        df = df.rename(columns=COMP_RENAME)
    for c in ALL_COMPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")  # 非数值强制 NaN
    return df


def parse_artifact_id(s):
    """'03部位1' -> 3，'01' -> 1（从采样点编号还原文物编号）。"""
    return pd.to_numeric(
        s.astype(str).str.extract(r"^(\d+)")[0], errors="coerce"
    )


def clean_composition(df, fill_na, miss_threshold):
    """填缺失 + 算总和/亏空 + 删高缺失列，返回 (清洗后df, 删除的列名)。"""
    df = df.copy()
    # 先在删除前按全部 14 列算"成分总和"和"亏空量"（Q1 的流失量特征）
    df["成分总和"] = df[ALL_COMPS].sum(axis=1, min_count=1)
    df["亏空量"] = (100.0 - df["成分总和"]).clip(lower=0)
    # 未检测 -> 0（低于检出限按 0 处理）
    df[ALL_COMPS] = df[ALL_COMPS].fillna(fill_na)
    # 删除缺失率过高的列
    miss_rate = (df[ALL_COMPS] == fill_na).mean() if fill_na == 0 else df[ALL_COMPS].isna().mean()
    dropped = [c for c in ALL_COMPS if miss_rate.get(c, 0) > miss_threshold]
    df = df.drop(columns=dropped)
    return df, dropped


# =========================== 1. 读入三个表单 =========================== #
xl = pd.ExcelFile(INPUT_FILE)
df1 = xl.parse("表单1")   # 文物编号/纹饰/类型/颜色/表面风化
df2 = xl.parse("表单2")   # 采样点 + 14 成分
df3 = xl.parse("表单3")   # 编号 + 表面风化 + 14 成分

report_lines = []
def report(msg=""):
    print(msg)
    report_lines.append(str(msg))

report(f"[1] 读入完成: 表单1 {df1.shape} | 表单2 {df2.shape} | 表单3 {df3.shape}")

# ======================= 2. 表单2：成分清洗 + 合并标签 ======================= #
known = load_composition(df2)                      # 中文列名 -> 英文简称
known["文物编号"] = parse_artifact_id(known["文物采样点"])  # 采样点 -> 文物编号
known, dropped1 = clean_composition(known, FILL_NA, MISS_THRESHOLD)

# 合并表单1 的标签（类型/纹饰/颜色/表面风化）
info = df1.copy()
info["文物编号"] = parse_artifact_id(info["文物编号"])
info["颜色"] = info["颜色"].fillna("未知")          # 表单1 有 1 个颜色缺失
known = known.merge(
    info[["文物编号", "纹饰", "类型", "颜色", "表面风化"]],
    on="文物编号", how="left",
)
report(f"[2] 合并标签后已知样品: {known.shape}（类型缺失数: {known['类型'].isna().sum()}）")

# ======================= 3. 表单3：未知样品清洗 ======================= #
unknown = load_composition(df3)
unknown = unknown.rename(columns={"文物编号": "样品编号"})
unknown, dropped3 = clean_composition(unknown, FILL_NA, MISS_THRESHOLD)

report(f"[3] 删除的高缺失成分列: 表单2 -> {dropped1} | 表单3 -> {dropped3}")

# ============ 4. 已知样品：保留成分列 + 按文物聚合版本 ============ #
COMP_USED = [c for c in ALL_COMPS if c not in set(dropped1)]  # 实际使用的成分列
known = known.rename(columns={"文物采样点": "采样点"})
META = ["文物编号", "采样点", "纹饰", "类型", "颜色", "表面风化", "成分总和", "亏空量"]
known_all = known[META + COMP_USED].copy()          # 69 行：每个采样点一条

# 多部位样品（如 03部位1/03部位2）按文物取均值，标签类列取第一个
agg = {c: "mean" for c in COMP_USED + ["成分总和", "亏空量"]}
agg.update({c: "first" for c in ["纹饰", "类型", "颜色", "表面风化"]})
known_artifact = known_all.groupby("文物编号").agg(agg).reset_index()  # 58 行

# ======================= 5. 写出 CSV + 数据报告 ======================= #
out_cols = [c for c in ["文物编号", "采样点", "纹饰", "类型", "颜色", "表面风化"] if c in known_all.columns]
known_all[out_cols + COMP_USED + ["成分总和", "亏空量"]].to_csv(
    "data_known_all.csv", index=False, encoding="utf-8-sig")
known_artifact[["文物编号", "纹饰", "类型", "颜色", "表面风化"]
               + COMP_USED + ["成分总和", "亏空量"]].to_csv(
    "data_known_artifact.csv", index=False, encoding="utf-8-sig")
unknown[["样品编号", "表面风化"] + COMP_USED + ["成分总和", "亏空量"]].to_csv(
    "data_unknown.csv", index=False, encoding="utf-8-sig")
report("[4] 已输出: data_known_all.csv / data_known_artifact.csv / data_unknown.csv")

# ----------------------- 数据质量报告 ----------------------- #
report("\n========== 数据质量报告 ==========")
report("\n-- 成分缺失率（清洗前，未检测比例） --")
miss = (df2[list(COMP_RENAME.keys())].isna().mean() * 100).round(1)
for name, m in miss.items():
    report(f"  {name:<16} {m:5.1f}%")

report("\n-- 类型 × 表面风化 列联表 + 卡方检验（Q1 用） --")
ct = pd.crosstab(known_all["类型"], known_all["表面风化"])
report(ct.to_string())
chi2, p, dof, _ = stats.chi2_contingency(ct)
report(f"  卡方 = {chi2:.2f}, p = {p:.4f}  ->  {'有关联' if p < 0.05 else '无显著关联'}")

report("\n-- 风化 vs 未风化：成分总和与亏空量对比（Q1 用） --")
for g, sub in known_all.groupby("表面风化"):
    report(f"  {g}: 样本数 {len(sub)}, 总和均值 {sub['成分总和'].mean():.1f}%, "
           f"亏空量均值 {sub['亏空量'].mean():.1f}%")

report("\n-- 各成分均值（按 风化 分组，Q1 统计表） --")
mean_tab = known_all.groupby("表面风化")[COMP_USED].mean().round(2)
report(mean_tab.to_string())

report("\n-- 成分总和分布 --")
report(f"  全体: min {known_all['成分总和'].min():.1f}%, "
       f"max {known_all['成分总和'].max():.1f}%, "
       f"mean {known_all['成分总和'].mean():.1f}%")
report(f"  超出 85%~105% 的样品数: "
       f"{((known_all['成分总和'] < 85) | (known_all['成分总和'] > 105)).sum()}")

report(f"\n-- 未知样品 {unknown.shape} --")
report(f"  风化: {unknown['表面风化'].value_counts().to_dict()}")

# 写报告文件
Path("data_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
report("\n[5] 数据报告已写入 data_report.txt")
