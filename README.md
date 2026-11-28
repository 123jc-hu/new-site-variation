# New-site variation

English | [中文](README.zh-CN.md)

Code and site-level summary results for the manuscript

> **Small sites and shifted scores in the evaluation of multi-site psychiatric fMRI classifiers**
> Jincheng Hu, Ping Xie, Jiaxin Li, Sha Wang, Mengchen Liu, Guoqian Jiang (Yanshan University)

Under leave-one-site-out evaluation, the AUC of a psychiatric fMRI classifier varies widely between held-out sites. The study asks how much of this variation reflects small sites, whether sites differ in how well patients are ranked above controls (ranking) or in where the scores of the whole site lie relative to the decision threshold (location), and how small a difference between two methods the available sites can resolve. It uses autism in ABIDE-I (17 sites), major depressive disorder (6 sites) and schizophrenia (4 sites) in the open SRPBS release, and nine traveling subjects scanned at 12 sites.

## Contents

| Path | What it holds |
|---|---|
| `*.py` | One script per experiment (see the table below); `*_report.py` writes the summary tables of that experiment |
| `tests/` | Tests for the steps that could fail silently: subject splits, label mapping, site roles, resampling and draw order. Some read the subject rosters and predictions that the scripts write (`outputs/T12A`, `T21`, `T22`, `T24`), so run those first; the deep-model tests need `torch-geometric` |
| `outputs/` | Site-level summary tables (`summary_*.csv`) of each experiment, the site counts and design settings of the power analysis (`outputs/T26/config.json`), and the patches applied to the published deep-model code (`outputs/T23/patches/`) |
| `paper/` | LaTeX sources, figures and PDFs of the manuscript and the Supplementary Material |

Per-participant files are not included. In `outputs/T24/summary_qc_by_site.csv` and `outputs/T25/summary_A.csv`, the traveling-subject rows are summed over participants for each site (and each day at ATT).

`abide_class_pure_sites.py` and `within_site_pair_model.py` come unchanged from the companion repository [class-pure-sites](https://github.com/123jc-hu/class-pure-sites). Code comments and docstrings are in Chinese; function and variable names are in English.

## Experiments

| ID | Script | Content | Manuscript |
|---|---|---|---|
| T21 | `srpbs_preprocess.py`, `srpbs_features.py`, `srpbs_signal.py` | SRPBS preprocessing, quality control and CC200 features | Sec. 2.2, Supp. S1 |
| T22 | `representation_factorial.py` | Representations and site handling under leave-one-site-out evaluation; tangent-space baseline | Sec. 3.1, Supp. S2 |
| T23 | `published_methods_benchmark.py` | Published deep models under the same splits | Sec. 3.6, Supp. S2 |
| E3 | `prediction_interval.py` | Random-effects prediction intervals for held-out sites | Sec. 2.4, 3.2 |
| T24 | `ts_preprocess.py`, `ts_features.py` | Traveling-subject preprocessing and features | Sec. 2.6, Supp. S1 |
| T25 | `ts_subspace.py` | Scanner bias, shared scanner subspace and projection | Sec. 3.4 |
| T26, T26b | `power_analysis.py`, `heterogeneity_signflip.py` | Power and study design; heterogeneity tests | Sec. 3.3, 3.6 |
| T27, T28 | `review_additions.py`, `revision_computations.py` | Additional and sensitivity calculations | Supp. S5 to S7 |
| thresholds | `threshold_analysis.py` | Default, out-of-site and local-control thresholds | Sec. 3.5, Supp. S5 |
| T30 | `inclass_calibration.py` | Calibration of the design variance | Supp. S7 |
| T31 | `sampling_null_and_location.py` | Same-site resampling and score location | Sec. 3.2, 3.5, Supp. S7 |
| T32, T33 | `location_checks.py`, `midpoint_and_same_subset.py` | Location regressions, shifts between protocol-matched sites, centering on local controls | Sec. 3.5, Supp. S5 |
| | `paper_figures.py` | Result figures, read from `outputs/` | |

The criteria for each analysis were fixed before it was run (Supplementary Section S8). Some scripts record hashes of internal task descriptions (`docs/tasks/`, `AGENTS.md`) that are not part of this repository; remove those file names from the provenance hashes before re-running.

## Data

The cohorts are not redistributed here.

* **ABIDE-I:** Preprocessed Connectomes Project release (CPAC, band-pass filtered, no global signal regression), CC200 time series, expected under `~/datasets_cache/ABIDE_PCP`. Run `python abide_class_pure_sites.py prepare` first; it writes the subject roster that the other scripts read.
* **SRPBS open release and traveling subjects:** DecNef Project Brain Data Repository, for registered users. The terms forbid redistribution, so no participant-level files are shared. Set the raw-data paths at the top of `srpbs_preprocess.py` (`RAW`, `METADATA`, `TEMPLATE`, the MNI ICBM 2009a template) and `ts_preprocess.py` (`RAW`). The CC200 atlas is read from the ADHD-200 Athena templates (`ATLAS` in `srpbs_preprocess.py`).

Derived arrays are cached under `~/datasets_cache/SRPBS_derived` and `~/datasets_cache/ABIDE_derived`.

## Published deep models

`published_methods_benchmark.py` runs BrainNetCNN and Brain Network Transformer, BrainGNN, BrainOOD and DeCI from their public repositories, checked out under `~/code_ext/T23/` at the commits recorded below, with the patches in `outputs/T23/patches/` applied.

| Repository | Commit |
|---|---|
| BrainNetworkTransformer (BrainNetCNN, BNT) | `8a588aadad0166209269fa114e5df4e42209e207` |
| BrainGNN_Pytorch | `1e337e7a13af5e4374343fda81ce11b62c5ce566` |
| BrainOOD | `3b047641625f8743389011425a2c3440509f9bd6` |
| DeCI | `0f70ecc3918d6b1eca6d719e10ee82b5141b91b1` |

## Running

Python 3.12 with the packages in `requirements.txt`. Run the scripts from the repository root; each writes to `outputs/<ID>/`. `python paper_figures.py` redraws the result figures from the summary tables.

## License

MIT (see `LICENSE`).
