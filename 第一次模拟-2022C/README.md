# 2022 国赛 C 题「古代玻璃制品的成分分析与鉴别」模拟赛项目

3 小时模拟赛成果：完整跑通「数据预处理 → 四问建模 → 结论输出」的竞赛流程。模型以简单、可解释为主（卡方检验 / K-means / LDA / Mann-Whitney）。

## 文件结构

```
d:\2022C\
│
├─ 附件.xlsx / C题.pdf        原始题目与数据（三个表单：样品信息/已知成分/未知成分）
├─ 思路框架.md                整体思路、3 小时时间规划、方法选型说明
├─ README.md                  本文件
│
├─ preprocess.py              ① 数据预处理
├─ data_known_all.csv         已知样品（69 个采样点，含标签）
├─ data_known_artifact.csv    已知样品（58 个文物，多部位取均值）
├─ data_unknown.csv           未知样品（8 个，待判别）
└─ data_report.txt            数据质量报告（缺失率/列联表/统计量）
│
├─ Q1\  风化与成分统计分析
│   ├─ q1_analysis.py        卡方检验 + 分组统计 + 风化前成分修正
│   ├─ q1_group_stats.csv    分组统计表（均值/中位数/标准差）
│   ├─ q1_plots.png          箱线图（K2O/PbO/SiO2/成分总和）
│   ├─ q1_corrected.csv      风化样品"风化前成分"修正结果
│   ├─ q1_corrected_plots.png 修正前后成分总和对比图
│   └─ 结论.md                可直接抄入论文的结论
│
├─ Q2\  玻璃亚类划分（聚类）
│   ├─ q2_cluster.py         K-means + 轮廓系数选 K + 合理性分析(Kruskal-Wallis)
│   ├─ q2_clustered.csv      每个文物的亚类划分（含亚类名称）
│   ├─ q2_cluster_profiles.csv 各亚类成分均值画像
│   ├─ q2_kw_analysis.csv    合理性分析表（差异倍数 + p 值）
│   ├─ q2_pca_scatter.png    PCA 散点图
│   ├─ q2_cluster_heatmap.png 亚类成分均值热图
│   └─ 结论.md
│
├─ Q3\  未知样品判别（分类）
│   ├─ q3_classify.py        LDA + 逻辑回归对照 + 阈值浮动敏感性分析
│   ├─ q3_results.csv        8 个未知样品的判别结果表（核心表）
│   ├─ q3_lda_coef.csv       LDA 判别系数（Q4 引用）
│   ├─ q3_threshold_sensitivity.csv 阈值浮动敏感性表
│   ├─ q3_pca_scatter.png    已知 + 未知样品 PCA 散点图
│   └─ 结论.md
│
└─ Q4\  成分差异分析与判别合理性论证
    ├─ q4_diff.py            Mann-Whitney U + Spearman 秩相关 + LDA 系数对照
    ├─ q4_diff_analysis.csv  成分差异分析表
    ├─ q4_lda_crossref.csv   差异检验 × LDA 判别系数对照表
    ├─ q4_mean_comparison.png 两类型成分均值对比柱状图
    └─ 结论.md
```

## 运行流程（按顺序）

```bash
python preprocess.py          # ① 预处理，生成 data_*.csv
python Q1/q1_analysis.py      # ② 第一问
python Q2/q2_cluster.py       # ③ 第二问
python Q3/q3_classify.py      # ④ 第三问
python Q4/q4_diff.py          # ⑤ 第四问
```

所有脚本用 `Path(__file__)` 定位数据，**在任何目录下运行都不会报路径错误**；输出文件自动写入各自所在文件夹。

## 核心结论速览

| 问 | 结论 |
|---|---|
| Q1 | 铅钡玻璃更易风化（p=0.002）；风化主要流失 K2O（4.76%→0.20%）；风化前成分已修正至总和 100% |
| Q2 | 高钾分 2 亚类（高钾高钙型/高硅低钾型）、铅钡分 3 亚类（高铅型/高硅中铅型/高钡含铜型），14/22 个成分组合差异显著 |
| Q3 | LDA 准确率 0.950，8 个未知样品判别完成；阈值 ±0.15 浮动结果全稳定，A8 为低置信样品 |
| Q4 | 6/11 成分差异显著（PbO 相差 138 倍）；判别系数 Top3 与 |Spearman ρ| Top3 完全一致，判别方法合理 |

## 依赖

pandas · numpy · scipy · matplotlib · seaborn · scikit-learn · openpyxl
