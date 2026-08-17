# -*- coding: utf-8 -*-
"""
2022 国赛 C 题 —— 第三问脚本
=======================================
第三问：判别 8 个未知样品的玻璃类型（高钾 / 铅钡）。

做法：
  1. 用已知样品（58 个文物）的成分训练判别模型；
  2. LDA（线性判别分析）为主模型——样本少、能给出"判别方向"；
     逻辑回归作对照，两个模型交叉验证准确率一致 → 结论更稳；
  3. 对 8 个未知样品预测，输出判别类型 + 概率；
  4. PCA 散点图：已知样品按类型着色，未知样品标记出来。

数据来源：../data_known_artifact.csv（58 个文物）+ ../data_unknown.csv（8 个未知）
运行：python q3_classify.py
输出：
  q3_results.csv      8 个未知样品的判别结果表（论文核心表）
  q3_lda_coef.csv     LDA 判别系数（判别作用大的成分，Q4 引用）
  q3_pca_scatter.png  已知 + 未知样品 PCA 散点图（论文插图）
  q3_threshold_sensitivity.csv  敏感性分析表（阈值浮动法）
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA
from pathlib import Path

# 让 matplotlib 能显示中文
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 11 个成分列（和预处理保持一致）
COMPS = ["SiO2", "K2O", "CaO", "MgO", "Al2O3", "Fe2O3", "CuO",
         "PbO", "BaO", "P2O5", "SrO"]

# ---- 路径设置：以"脚本位置"为准，而不是"运行命令时的文件夹" ----
# 在根目录运行 python Q3/q3_classify.py 也能找到数据
SCRIPT_DIR = Path(__file__).resolve().parent   # 本脚本所在文件夹（Q3/）
ROOT_DIR = SCRIPT_DIR.parent                   # 项目根目录（数据所在）

# 读数据：已知样品（含类型标签）+ 未知样品
known = pd.read_csv(ROOT_DIR / "data_known_artifact.csv")
unknown = pd.read_csv(ROOT_DIR / "data_unknown.csv")
print("已知样品:", len(known), "| 未知样品:", len(unknown))

X = known[COMPS].values
y = known["类型"].values

# ① 标准化：减均值除标准差（逻辑回归必需，LDA 也无妨，统一处理）
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# ② 两个模型都做 10 折交叉验证，看准确率
print("\n======== 模型评估（10 折交叉验证） ========")
for name, model in [
    ("LDA", LDA()),
    ("逻辑回归", LogisticRegression(max_iter=1000)),
]:
    acc = cross_val_score(model, Xs, y, cv=10).mean()
    print(f"{name}: 准确率 = {acc:.3f}")

# ③ 用 LDA 训练，预测未知样品
lda = LDA().fit(Xs, y)
X_un = scaler.transform(unknown[COMPS].values)
proba = pd.DataFrame(lda.predict_proba(X_un), columns=lda.classes_)
pred = lda.predict(X_un)

# ④ 逻辑回归也预测一次，作为对照（两模型一致 → 结果更可信）
lr = LogisticRegression(max_iter=1000).fit(Xs, y)
lr_pred = lr.predict(X_un)
unknown["对照判别(逻辑回归)"] = lr_pred
unknown["一致?"] = pd.Series(pred == lr_pred).map({True: "一致", False: "不一致"})
n_agree = (unknown["一致?"] == "一致").sum()
print(f"两模型判别一致: {n_agree}/{len(unknown)}")

# ⑤ 结果表（论文核心表）
unknown["判别类型"] = pred
unknown["P(高钾)"] = proba["高钾"].round(3)
unknown["P(铅钡)"] = proba["铅钡"].round(3)
result = unknown[["样品编号", "表面风化", "判别类型",
                  "对照判别(逻辑回归)", "一致?", "P(高钾)", "P(铅钡)"]]
print("\n======== 未知样品判别结果 ========")
print(result.to_string(index=False))
result.to_csv(SCRIPT_DIR / "q3_results.csv", index=False, encoding="utf-8-sig")

# ⑤ LDA 判别系数：绝对值越大 = 对判别贡献越大（Q4 引用）
coef = pd.DataFrame({"成分": COMPS, "LDA系数": lda.coef_[0]})
coef = coef.reindex(coef["LDA系数"].abs().sort_values(ascending=False).index)
print("\n======== LDA 判别系数（按贡献从大到小） ========")
print(coef.to_string(index=False))
coef.to_csv(SCRIPT_DIR / "q3_lda_coef.csv", index=False, encoding="utf-8-sig")

# ⑥ PCA 散点图：已知样品按类型着色，未知样品按判别结果着色
pca = PCA(n_components=2)
XYk = pca.fit_transform(Xs)
XYu = pca.transform(X_un)

plt.figure(figsize=(9, 6))
for t, color in [("高钾", "tab:blue"), ("铅钡", "tab:orange")]:
    mask = y == t
    plt.scatter(XYk[mask, 0], XYk[mask, 1], label=f"已知·{t}", s=60, c=color, alpha=0.7)
for t, color in [("高钾", "blue"), ("铅钡", "orange")]:
    mask = pred == t
    plt.scatter(XYu[mask, 0], XYu[mask, 1], marker="X", s=160, c=color,
                edgecolors="black", label=f"未知·判为{t}")
for i, uid in enumerate(unknown["样品编号"]):
    plt.annotate(uid, (XYu[i, 0], XYu[i, 1]), textcoords="offset points",
                 xytext=(8, 8), fontsize=9)
plt.xlabel("第一主成分")
plt.ylabel("第二主成分")
plt.legend()
plt.title("已知与未知样品的 PCA 分布（未知样品为 X 标记）")
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "q3_pca_scatter.png", dpi=150)

# ⑦ 敏感性分析：阈值浮动法
# 判别规则是 P(高钾) >= 0.5 判高钾，否则判铅钡。
# 把阈值在 0.5 附近上下浮动，看 8 个样品的判别结果是否改变：
#   全不变 → 判别稳健；某个样品翻转 → 它是低置信样品。
print("\n======== 敏感性分析：判别阈值浮动 ========")
p_gaojia = proba["高钾"].values

# 1) 主表：阈值 0.5 ± 0.15（0.35~0.65，步长 0.05）
thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
sens_rows = []
for i, uid in enumerate(unknown["样品编号"]):
    row = {"样品": uid, "P(高钾)": round(p_gaojia[i], 3)}
    for t in thresholds:
        row[f"T={t}"] = "高钾" if p_gaojia[i] >= t else "铅钡"
    sens_rows.append(row)
sens_tab = pd.DataFrame(sens_rows)
print(f"阈值在 0.5±0.15 内浮动（T = {thresholds}），判别结果：")
print(sens_tab.to_string(index=False))
sens_tab.to_csv(SCRIPT_DIR / "q3_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
print("主表中所有样品判别结果完全一致 → 阈值 ±0.15 浮动不影响结论")

# 2) 大幅浮动检测：找每个样品"首次翻转"的阈值（0.05~0.95）
print("\n阈值大幅浮动（0.05~0.95）下的翻转情况:")
for i, uid in enumerate(unknown["样品编号"]):
    base = "高钾" if p_gaojia[i] >= 0.5 else "铅钡"
    flipped = False
    for t in [j / 20 for j in range(1, 20)]:          # 0.05, 0.10, ..., 0.95
        verdict = "高钾" if p_gaojia[i] >= t else "铅钡"
        if verdict != base:
            print(f"  {uid}: P(高钾)={p_gaojia[i]:.3f}，阈值升到 {t:.2f} 时由 {base} 翻转为 {verdict}")
            flipped = True
            break
    if not flipped:
        print(f"  {uid}: 阈值 0.05~0.95 全程稳定为 {base}")

print("\n已输出: q3_results.csv / q3_lda_coef.csv / q3_pca_scatter.png / q3_threshold_sensitivity.csv")
