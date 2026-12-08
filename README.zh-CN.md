# New-site variation

[English](README.md) | 中文

论文的代码与站点层汇总结果：

> **Pooled AUC can mask within-site discrimination: evaluating diagnostic classification and site correction in multi-site psychiatric fMRI**
> Jincheng Hu, Ping Xie, Jiaxin Li, Sha Wang, Mengchen Liu, Guoqian Jiang（燕山大学）

多站点精神疾病 fMRI 分类研究常把不同站点的被试放在一起计算合并 AUC。在加性站点模型下，合并 AUC 混合了站点内区分能力（站点内把病人排在对照之前的程度）与位置（整个站点的分数相对阈值落在哪里）。本研究提出站点分解评估框架（Site-Resolved Evaluation，SiRE），把合并 AUC 及其变化拆成站点内和跨站点两部分，并给出检出方法差异需要多少站点；研究用它读取留出分数（RQ1）、检验站点校正（RQ2）和比较方法（RQ3）。数据为 ABIDE-I（17 个站点）和 ABIDE-II（13 个站点，事先写定的复现）的孤独症，SRPBS 开放版的重度抑郁障碍（6 个站点）和精神分裂症（4 个站点），以及在 12 个站点扫描的 9 名旅行被试。

## 内容

| 路径 | 内容 |
|---|---|
| `*.py` | 每个实验一个脚本（见下表）；`*_report.py` 写该实验的汇总表 |
| `tests/` | 只覆盖错了不报错、会悄悄算错的步骤：被试划分、标签对应、站点角色、重抽与抽取顺序。部分测试读取脚本写出的被试名单和预测（`outputs/T12A`、`T21`、`T22`、`T24`），需先运行对应脚本；`test_abide2_replication.py` 读取 ABIDE-II 名单（见“数据”）；深度模型的测试需要 `torch-geometric` |
| `outputs/` | 各实验的站点层汇总表（`summary_*.csv`），功效分析的各站人数与设计参数（`outputs/T26/config.json`），以及对已发表深度模型代码所打的补丁（`outputs/T23/patches/`） |
| `paper/` | 正文与补充材料的 LaTeX 源文件、图和 PDF |

不包含逐被试文件。`outputs/T24/summary_qc_by_site.csv` 与 `outputs/T25/summary_A.csv` 中的旅行被试行已按站点（ATT 另按天）对被试求和。

`abide_class_pure_sites.py` 与 `within_site_pair_model.py` 原样取自配套仓库 [class-pure-sites](https://github.com/123jc-hu/class-pure-sites)。代码注释与文档字符串为中文，函数名与变量名为英文。

## 实验

| 编号 | 脚本 | 内容 | 论文位置 |
|---|---|---|---|
| T21 | `srpbs_preprocess.py`、`srpbs_features.py`、`srpbs_signal.py` | SRPBS 预处理、质控与 CC200 特征 | 第 2.1 节，补充 S1 |
| T22 | `representation_factorial.py` | 留一站点评估下的表示与站点处理；切空间基线 | 第 2.2、3.3 节，补充 S2 |
| T23 | `published_methods_benchmark.py` | 已发表深度模型，使用相同划分 | 第 2.8、3.3 节，补充 S2 |
| E3 | `prediction_interval.py` | 留出站点的随机效应预测区间 | 第 2.8、3.3 节，补充 S7 |
| T24 | `ts_preprocess.py`、`ts_features.py` | 旅行被试预处理与特征 | 第 2.1 节，补充 S1 |
| T25 | `ts_subspace.py` | 扫描仪偏差、共享扫描仪子空间与投影 | 第 2.7、3.2 节，补充 S7 |
| T26、T26b | `power_analysis.py`、`heterogeneity_signflip.py` | 功效与研究设计；异质性检验 | 第 2.5、2.8、3.3 节，补充 S6、S7 |
| T27、T28 | `review_additions.py`、`revision_computations.py` | 补充计算与敏感性分析 | 补充 S5 至 S7 |
| thresholds | `threshold_analysis.py` | 默认阈值、站外分数阈值与本地对照阈值 | 第 2.6、3.1 节，补充 S5 |
| T30 | `inclass_calibration.py` | 设计方差的校准 | 补充 S7 |
| T31 | `sampling_null_and_location.py` | 同站零分布与分数位置 | 第 2.6、2.8、3.1、3.3 节，补充 S5、S7 |
| T32、T33 | `location_checks.py`、`midpoint_and_same_subset.py` | 位置回归、协议一致站点间的平移、本地对照居中 | 第 2.6、3.1 节，补充 S5 |
| T42 | `abide2_replication.py` | ABIDE-II 复现，判据预先写定 | 第 2.1 节、第 3 节，补充 S1、S8 |
| | `abide2_site_auc.py` | 由 T42 的预测得到 ABIDE-II 各站点的站点内 AUC，供图 2a 使用 | 第 3.1 节 |
| T43 | `harmonization_decomposition.py` | 留一站点评估下的站点校正；`decomposition(y, z, s)` 按标签 `y`、分数 `z` 和站点 `s` 把合并 AUC 拆成站点内配对与跨站对（式 1），两组分数的结果相减即得变化的拆分 | 第 2.7、3.2 节，补充 S2 |
| T44 | `offsets_ranking_location.py` | 校正后再做分数居中；排名一致性参照；站点位置与病例比例、年龄、头动的关系 | 第 2.7、2.8、3.2、3.3 节，补充 S2、S4、S7 |
| T45 | `harmonization_svm.py` | 径向基核支持向量机下的站点校正 | 第 2.7、3.2 节，补充 S2 |
| T46 | `random_split_combat.py` | ABIDE-I 随机十折划分下的 ComBat | 第 2.7、3.2 节，补充 S2 |
| T47 | `split_scheme_comparison.py` | 四个队列中随机划分与留一站点评估的比较 | 第 2.6、3.1 节，补充 S7 |
| minimum_sites | `minimum_sites.py` | 最小站点数公式：`minimum_sites(delta, per_group, correlation)` 给出任一计划中的比较所需的站点数 | 第 2.5、3.3 节，补充 S7 |
| | `paper_figures.py` | 结果图，读取 `outputs/` | |

补充材料第 S8 节列出运行前写定的判据及其结果，以及之后补做的分析。部分脚本记录了内部任务说明（`docs/tasks/`、`AGENTS.md`）的哈希，这些文件不在本仓库中；重跑前请从溯源哈希列表中去掉这些文件名。

## 数据

本仓库不再分发任何队列数据。

* **ABIDE-I：** Preprocessed Connectomes Project 发布版（CPAC，带通滤波，不做全脑信号回归），CC200 时间序列，默认位于 `~/datasets_cache/ABIDE_PCP`。先运行 `python abide_class_pure_sites.py prepare`，它会写出其余脚本读取的被试名单。
* **ABIDE-II：** DCAN 衍生数据（Gordon 分区加 FreeSurfer 皮层下区域，共 352 个区域；DCAN 滤波后的时间序列含全脑信号回归），由配套仓库的 `abide2_prepare.py` 下载并质控，默认位于 `~/datasets_cache/ABIDE2_DCAN`。`abide2_replication.py` 读取该脚本写出的名单（脚本顶部的 `PAPER_A`，默认 `~/class-pure-sites/outputs/T14B/stage1/completed.csv`）；先运行 `python abide2_replication.py prepare`。
* **SRPBS 开放版与旅行被试：** DecNef Project Brain Data Repository，注册用户可获取。其条款禁止再分发，因此不共享任何逐被试文件。原始数据路径在 `srpbs_preprocess.py` 顶部（`RAW`、`METADATA`、`TEMPLATE`，即 MNI ICBM 2009a 模板）与 `ts_preprocess.py`（`RAW`）中设置。CC200 图谱取自 ADHD-200 Athena 模板（`srpbs_preprocess.py` 中的 `ATLAS`）。

派生数组缓存在 `~/datasets_cache/SRPBS_derived` 与 `~/datasets_cache/ABIDE_derived`。

## 已发表的深度模型

`published_methods_benchmark.py` 运行 BrainNetCNN 与 Brain Network Transformer、BrainGNN、BrainOOD 和 DeCI。各模型取自其公开仓库，检出到 `~/code_ext/T23/` 下的下列提交，并打上 `outputs/T23/patches/` 中的补丁。

| 仓库 | 提交 |
|---|---|
| BrainNetworkTransformer（BrainNetCNN、BNT） | `8a588aadad0166209269fa114e5df4e42209e207` |
| BrainGNN_Pytorch | `1e337e7a13af5e4374343fda81ce11b62c5ce566` |
| BrainOOD | `3b047641625f8743389011425a2c3440509f9bd6` |
| DeCI | `0f70ecc3918d6b1eca6d719e10ee82b5141b91b1` |

## 运行

Python 3.12，依赖见 `requirements.txt`。在仓库根目录运行各脚本，结果写入 `outputs/<编号>/`。`python paper_figures.py` 从汇总表重画结果图。图 1、图形摘要和补充图 S5 的绘图代码不在本仓库中；图 S5 要用每名被试的留出分数重算同站零分布，其百分位数见 `outputs/T31/summary_sampling_null.csv` 与 `outputs/T42/summary_sampling_null.csv`。

## 许可证

MIT（见 `LICENSE`）。
