# -*- coding: utf-8 -*-
"""
2022 国赛 C 题 —— 第二问脚本
=======================================
第二问：把高钾玻璃、铅钡玻璃各自划分成几个"亚类"。

做法：
  1. 两类分别聚类（成分结构不同，不能混在一起）；
  2. 先标准化（各成分数值大小差别大，不标准化会让数值大的成分
     在聚类中权重过大）；
  3. K-means 试 K=2~5，用"轮廓系数"选最好的 K（越大说明类内越紧、
     类间越分得开）；
  4. 敏感性分析：换层次聚类再聚一次，用"兰德指数"看两种方法
     划分的一致程度（越接近 1 = 划分越稳定）。

数据来源：data_known_artifact.csv（58 个文物，已按文物聚合）
运行：python q2_cluster.py
输出：
  q2_clustered.csv         每个文物所属亚类（含亚类名称，论文"划分方案表"）
  q2_cluster_profiles.csv  各亚类成分均值（亚类"画像"）
  q2_pca_scatter.png       PCA 二维散点图（看聚类是否分得开）
  q2_cluster_heatmap.png   亚类成分均值热图（论文插图）
  q2_kw_analysis.csv       合理性分析表（差异倍数 + Kruskal-Wallis p 值）
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from scipy.stats import kruskal
from pathlib import Path

# 让 matplotlib 能显示中文
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 11 个成分列（和预处理保持一致）
COMPS = ["SiO2", "K2O", "CaO", "MgO", "Al2O3", "Fe2O3", "CuO",
         "PbO", "BaO", "P2O5", "SrO"]

# 亚类命名（按各亚类的成分画像特征起的名字，论文"划分方案表"用）
# 说明：K-means 的亚类编号顺序是"任意"的，本脚本固定 random_state=42
#       保证每次运行编号一致；若更换数据或随机种子，请按打印出的
#       画像表核对编号与名字的对应关系。
SUBNAME = {
    # 高钾（K=2 的实际分组，编号以脚本输出为准）
    ("高钾", 1): "高钾高钙型",   # K2O 9.6%、CaO 6.4%（9 个样本）
    ("高钾", 2): "高硅低钾型",   # SiO2 85.1%、K2O 2.9%（9 个样本）
    ("铅钡", 1): "高铅型",       # PbO 45%
    ("铅钡", 2): "高硅中铅型",   # SiO2 54%、PbO 25%
    ("铅钡", 3): "高钡含铜型",   # BaO 29%、CuO 7%
}

# ---- 路径设置：以"脚本位置"为准，而不是"运行命令时的文件夹" ----
# 相对路径是相对你敲 python 命令时所在的文件夹解析的，在根目录运行
# python Q2/q2_cluster.py 时，"../" 会指到 d:\ 而找不到数据。
# __file__ 是脚本自身的路径，用它定位，任何地方运行都不出错。
SCRIPT_DIR = Path(__file__).resolve().parent   # 本脚本所在文件夹（Q2/）
ROOT_DIR = SCRIPT_DIR.parent                   # 项目根目录（数据所在）

# 读按文物聚合的数据（避免同一文物多个采样点重复计数）
df = pd.read_csv(ROOT_DIR / "data_known_artifact.csv")
print("样本数:", len(df), "| 类型分布:", df["类型"].value_counts().to_dict())

membership = []      # 收集每个文物的亚类编号，最后合并回 df
profiles = []        # 收集各类型的亚类成分均值表

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))    # PCA 散点图
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))    # 亚类均值热图

for i, typ in enumerate(["高钾", "铅钡"]):
    print(f"\n{'='*50}\n类型：{typ}")
    sub = df[df["类型"] == typ].copy()

    # ① 标准化：减均值除标准差，让 11 个成分"量纲"一致
    scaler = StandardScaler()
    X = scaler.fit_transform(sub[COMPS])

    # ② 试 K=2~5，用轮廓系数选最好的 K
    best_k, best_score = 2, -1
    print("\n各 K 的轮廓系数（越大越好）:")
    for k in range(2, 6):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        print(f"  K={k}: 轮廓系数={score:.3f}")
        if score > best_score:
            best_k, best_score = k, score
    print(f"→ 轮廓系数最优 K={best_k}（轮廓系数={best_score:.3f}）")

    # 论文方案：高钾取 K=2。轮廓系数与 K=3 几乎相同（0.316 vs 0.315），
    # 而 K=3 会分出一个仅 1 个样本的孤立亚类（高铝高磷型，Al2O3 10.6%），
    # 缺乏实际意义；取 K=2 划分更简洁稳健，该取舍写入论文敏感性分析。
    if typ == "高钾":
        best_k = 2
        print("→ 论文方案：高钾采用 K=2（K=3 孤立类问题见敏感性分析）")

    # ③ 用选出的 K 聚类，亚类号从 1 开始编号
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    sub["亚类"] = km.fit_predict(X) + 1
    print(f"各亚类样本数: {sub.groupby('亚类').size().to_dict()}")

    # ④ 敏感性分析：换层次聚类，用兰德指数比较两种划分是否一致
    hier = AgglomerativeClustering(n_clusters=best_k)
    hier_labels = hier.fit_predict(X)
    ari = adjusted_rand_score(sub["亚类"], hier_labels)
    print(f"敏感性：K-means vs 层次聚类 兰德指数={ari:.3f}（>0.7 说明划分稳定）")

    # ⑤ 亚类成分均值画像（论文表格：每个亚类的平均成分）
    profile = sub.groupby("亚类")[COMPS].mean().round(1).reset_index()
    profile.insert(0, "类型", typ)
    profile.insert(2, "亚类名称",
                   profile["亚类"].map(lambda a: SUBNAME.get((typ, a), "未知")))
    print(f"\n各亚类成分均值（%）:\n{profile.to_string()}")
    profiles.append(profile)
    sub["亚类名称"] = sub["亚类"].map(lambda a: SUBNAME.get((typ, a), "未知"))
    membership.append(sub[["文物编号", "类型", "亚类", "亚类名称"]])

    # ⑥ PCA 把 11 维压成 2 维画散点，颜色 = 亚类
    XY = PCA(n_components=2).fit_transform(X)
    sns.scatterplot(x=XY[:, 0], y=XY[:, 1], hue=sub["亚类"],
                    palette="Set2", s=80, ax=axes1[i])
    axes1[i].set_title(f"{typ}玻璃 亚类分布（PCA 降维展示）")
    axes1[i].set_xlabel("第一主成分")
    axes1[i].set_ylabel("第二主成分")

    # ⑦ 亚类均值热图：一行一个亚类，颜色深 = 含量高
    sns.heatmap(profile[COMPS], annot=True, fmt=".0f", cmap="YlOrRd",
                ax=axes2[i], cbar_kws={"label": "含量(%)"})
    axes2[i].set_title(f"{typ}玻璃 各亚类成分画像")
    axes2[i].set_yticklabels(profile["亚类名称"])
    axes2[i].set_xlabel("")
    axes2[i].set_ylabel("亚类")

# ---- 保存结果 ----
mem = pd.concat(membership)
pd.concat(profiles).to_csv(SCRIPT_DIR / "q2_cluster_profiles.csv", encoding="utf-8-sig")
df = df.merge(mem, on=["文物编号", "类型"], how="left")
df[["文物编号", "类型", "亚类", "亚类名称"] + COMPS].to_csv(
    SCRIPT_DIR / "q2_clustered.csv", index=False, encoding="utf-8-sig")

fig1.tight_layout()
fig2.tight_layout()
fig1.savefig(SCRIPT_DIR / "q2_pca_scatter.png", dpi=150)
fig2.savefig(SCRIPT_DIR / "q2_cluster_heatmap.png", dpi=150)

# 划分方案速览
print("\n======== 划分方案速览 ========")
print(mem.groupby(["类型", "亚类名称"]).size().to_string())

# ---- 合理性分析：倍数法 + Kruskal-Wallis 检验 ----
# 目的：证明"按这些成分划分亚类"有统计依据。
#   倍数法：每个成分在亚类间 最高均值/最低均值，看差异够不够大；
#   Kruskal-Wallis：非参数方差分析（不要求正态），p<0.05 说明该成分
#   在亚类间差异显著，是支撑划分的"判别成分"。
print("\n======== 合理性分析 ========")
kw_rows = []
for typ in ["高钾", "铅钡"]:
    sub = df[df["类型"] == typ].copy()
    means = sub.groupby("亚类")[COMPS].mean()          # 各亚类成分均值
    for c in COMPS:
        m = means[c]
        lo_idx, hi_idx = m.idxmin(), m.idxmax()        # 均值最低/最高的亚类
        # Kruskal-Wallis：检验该成分在各亚类间是否差异显著
        p = kruskal(*[g.values for _, g in sub.groupby("亚类")[c]]).pvalue
        kw_rows.append({
            "类型": typ, "成分": c,
            "最低亚类": SUBNAME.get((typ, lo_idx), str(lo_idx)),
            "最低均值%": round(m.min(), 1),
            "最高亚类": SUBNAME.get((typ, hi_idx), str(hi_idx)),
            "最高均值%": round(m.max(), 1),
            "差异倍数": round(m.max() / m.min(), 1) if m.min() > 0 else "",
            "KW_p": round(p, 3),
        })

kw_tab = pd.DataFrame(kw_rows)
kw_tab["判别成分?"] = (kw_tab["KW_p"] < 0.05).map({True: "是", False: "否"})
print(kw_tab.to_string(index=False))
kw_tab.to_csv(SCRIPT_DIR / "q2_kw_analysis.csv", index=False, encoding="utf-8-sig")
n_sig = (kw_tab["KW_p"] < 0.05).sum()
print(f"\np<0.05 的判别成分共 {n_sig}/{len(kw_tab)} 个 —— 划分有统计依据")
print("\n已输出: q2_clustered.csv / q2_cluster_profiles.csv / q2_pca_scatter.png / q2_cluster_heatmap.png / q2_kw_analysis.csv")
