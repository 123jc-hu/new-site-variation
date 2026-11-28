# New-site variation

[English](README.md) | 中文

论文的代码与站点层汇总结果：

> **Small sites and shifted scores in the evaluation of multi-site psychiatric fMRI classifiers**
> Jincheng Hu, Ping Xie, Jiaxin Li, Sha Wang, Mengchen Liu, Guoqian Jiang（燕山大学）

在留一站点评估下，精神疾病 fMRI 分类器的 AUC 在留出站点之间差别很大。本研究问三件事：这种差别有多少来自站点人少；站点之间不同的，是把病人排在对照之前的能力（排序），还是整个站点的分数相对判别阈值落在哪里（位置）；现有站点能分辨两种方法之间多小的差。数据为 ABIDE-I 的孤独症（17 个站点），SRPBS 开放版的重度抑郁障碍（6 个站点）和精神分裂症（4 个站点），以及在 12 个站点扫描的 9 名旅行被试。

## 内容

| 路径 | 内容 |
|---|---|
| `*.py` | 每个实验一个脚本（见下表）；`*_report.py` 写该实验的汇总表 |
| `tests/` | 只覆盖错了不报错、会悄悄算错的步骤：被试划分、标签对应、站点角色、重抽与抽取顺序。部分测试读取脚本写出的被试名单和预测（`outputs/T12A`、`T21`、`T22`、`T24`），需先运行对应脚本；深度模型的测试需要 `torch-geometric` |
| `outputs/` | 各实验的站点层汇总表（`summary_*.csv`），功效分析的各站人数与设计参数（`outputs/T26/config.json`），以及对已发表深度模型代码所打的补丁（`outputs/T23/patches/`） |
| `paper/` | 正文与补充材料的 LaTeX 源文件、图和 PDF |

不包含逐被试文件。`outputs/T24/summary_qc_by_site.csv` 与 `outputs/T25/summary_A.csv` 中的旅行被试行已按站点（ATT 另按天）对被试求和。

`abide_class_pure_sites.py` 与 `within_site_pair_model.py` 原样取自配套仓库 [class-pure-sites](https://github.com/123jc-hu/class-pure-sites)。代码注释与文档字符串为中文，函数名与变量名为英文。

## 实验

| 编号 | 脚本 | 内容 | 论文位置 |
|---|---|---|---|
| T21 | `srpbs_preprocess.py`、`srpbs_features.py`、`srpbs_signal.py` | SRPBS 预处理、质控与 CC200 特征 | 第 2.2 节，补充 S1 |
| T22 | `representation_factorial.py` | 留一站点评估下的表示与站点处理；切空间基线 | 第 3.1 节，补充 S2 |
| T23 | `published_methods_benchmark.py` | 已发表深度模型，使用相同划分 | 第 3.6 节，补充 S2 |
| E3 | `prediction_interval.py` | 留出站点的随机效应预测区间 | 第 2.4、3.2 节 |
| T24 | `ts_preprocess.py`、`ts_features.py` | 旅行被试预处理与特征 | 第 2.6 节，补充 S1 |
| T25 | `ts_subspace.py` | 扫描仪偏差、共享扫描仪子空间与投影 | 第 3.4 节 |
| T26、T26b | `power_analysis.py`、`heterogeneity_signflip.py` | 功效与研究设计；异质性检验 | 第 3.3、3.6 节 |
| T27、T28 | `review_additions.py`、`revision_computations.py` | 补充计算与敏感性分析 | 补充 S5 至 S7 |
| thresholds | `threshold_analysis.py` | 默认阈值、站外分数阈值与本地对照阈值 | 第 3.5 节，补充 S5 |
| T30 | `inclass_calibration.py` | 设计方差的校准 | 补充 S7 |
| T31 | `sampling_null_and_location.py` | 同站重抽与分数位置 | 第 3.2、3.5 节，补充 S7 |
| T32、T33 | `location_checks.py`、`midpoint_and_same_subset.py` | 位置回归、协议一致站点间的平移、本地对照居中 | 第 3.5 节，补充 S5 |
| | `paper_figures.py` | 结果图，读取 `outputs/` | |

每项分析的判据均在运行前写定（补充材料第 S8 节）。部分脚本记录了内部任务说明（`docs/tasks/`、`AGENTS.md`）的哈希，这些文件不在本仓库中；重跑前请从溯源哈希列表中去掉这些文件名。

## 数据

本仓库不再分发任何队列数据。

* **ABIDE-I：** Preprocessed Connectomes Project 发布版（CPAC，带通滤波，不做全局信号回归），CC200 时间序列，默认位于 `~/datasets_cache/ABIDE_PCP`。先运行 `python abide_class_pure_sites.py prepare`，它会写出其余脚本读取的被试名单。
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

Python 3.12，依赖见 `requirements.txt`。在仓库根目录运行各脚本，结果写入 `outputs/<编号>/`。`python paper_figures.py` 从汇总表重画结果图。

## 许可证

MIT（见 `LICENSE`）。
