# New-site variation

English | [中文](README.zh-CN.md)

Code and site-level summary results for the manuscript

> **Pooled AUC can mask within-site discrimination: evaluating diagnostic classification and site correction in multi-site psychiatric fMRI**
> Jincheng Hu, Ping Xie, Jiaxin Li, Sha Wang, Mengchen Liu, Guoqian Jiang (Yanshan University)

Multi-site psychiatric fMRI classifiers are commonly evaluated by a pooled AUC over participants from all sites. Under an additive site model the pooled AUC mixes within-site discrimination, how well patients are scored above controls within a site, with location, where the scores of a whole site lie relative to the threshold. The study proposes Site-Resolved Evaluation (SiRE), which splits the pooled AUC and its changes into within-site and cross-site parts and gives the number of sites needed to detect a method difference, and uses it when held-out scores are read (RQ1), when sites are corrected for (RQ2) and when methods are compared (RQ3). It uses autism in ABIDE-I (17 sites) and ABIDE-II (13 sites, a prespecified replication), major depressive disorder (6 sites) and schizophrenia (4 sites) in the open SRPBS release, and nine traveling subjects scanned at 12 sites.

## Contents

| Path | What it holds |
|---|---|
| `*.py` | One script per experiment (see the table below); `*_report.py` writes the summary tables of that experiment |
| `tests/` | Tests for the steps that could fail silently: subject splits, label mapping, site roles, resampling and draw order. Some read the subject rosters and predictions that the scripts write (`outputs/T12A`, `T21`, `T22`, `T24`), so run those first; `test_abide2_replication.py` reads the ABIDE-II roster (see Data); the deep-model tests need `torch-geometric` |
| `outputs/` | Site-level summary tables (`summary_*.csv`) of each experiment, the site counts and design settings of the power analysis (`outputs/T26/config.json`), and the patches applied to the published deep-model code (`outputs/T23/patches/`) |
| `paper/` | LaTeX sources, figures and PDFs of the manuscript and the Supplementary Material |

Per-participant files are not included. In `outputs/T24/summary_qc_by_site.csv` and `outputs/T25/summary_A.csv`, the traveling-subject rows are summed over participants for each site (and each day at ATT).

`abide_class_pure_sites.py` and `within_site_pair_model.py` come unchanged from the companion repository [class-pure-sites](https://github.com/123jc-hu/class-pure-sites). Code comments and docstrings are in Chinese; function and variable names are in English.

## Experiments

| ID | Script | Content | Manuscript |
|---|---|---|---|
| T21 | `srpbs_preprocess.py`, `srpbs_features.py`, `srpbs_signal.py` | SRPBS preprocessing, quality control and CC200 features | Sec. 2.1, Supp. S1 |
| T22 | `representation_factorial.py` | Representations and site handling under leave-one-site-out evaluation; tangent-space baseline | Sec. 2.2, 3.3, Supp. S2 |
| T23 | `published_methods_benchmark.py` | Published deep models under the same splits | Sec. 2.8, 3.3, Supp. S2 |
| E3 | `prediction_interval.py` | Random-effects prediction intervals for held-out sites | Sec. 2.8, 3.3, Supp. S7 |
| T24 | `ts_preprocess.py`, `ts_features.py` | Traveling-subject preprocessing and features | Sec. 2.1, Supp. S1 |
| T25 | `ts_subspace.py` | Scanner bias, shared scanner subspace and projection | Sec. 2.7, 3.2, Supp. S7 |
| T26, T26b | `power_analysis.py`, `heterogeneity_signflip.py` | Power and study design; heterogeneity tests | Sec. 2.5, 2.8, 3.3, Supp. S6, S7 |
| T27, T28 | `review_additions.py`, `revision_computations.py` | Additional and sensitivity calculations | Supp. S5 to S7 |
| thresholds | `threshold_analysis.py` | Default, out-of-site and local-control thresholds | Sec. 2.6, 3.1, Supp. S5 |
| T30 | `inclass_calibration.py` | Calibration of the design variance | Supp. S7 |
| T31 | `sampling_null_and_location.py` | Same-site null and score location | Sec. 2.6, 2.8, 3.1, 3.3, Supp. S5, S7 |
| T32, T33 | `location_checks.py`, `midpoint_and_same_subset.py` | Location regressions, shifts between protocol-matched sites, centering on local controls | Sec. 2.6, 3.1, Supp. S5 |
| T42 | `abide2_replication.py` | ABIDE-II replication with criteria fixed in advance | Sec. 2.1, 3, Supp. S1, S8 |
| | `abide2_site_auc.py` | Within-site AUC of each ABIDE-II site from the T42 predictions, for Fig. 2a | Sec. 3.1 |
| T43 | `harmonization_decomposition.py` | Site corrections under leave-one-site-out evaluation; `decomposition(y, z, s)` splits the pooled AUC of labels `y`, scores `z` and sites `s` into within-site and cross-site pairs (Eq. 1), and its difference between two sets of scores gives the split of a change | Sec. 2.7, 3.2, Supp. S2 |
| T44 | `offsets_ranking_location.py` | Corrections followed by score centering; rank-agreement reference; site location against case fraction, age and motion | Sec. 2.7, 2.8, 3.2, 3.3, Supp. S2, S4, S7 |
| T45 | `harmonization_svm.py` | Site corrections with a radial basis function support vector machine | Sec. 2.7, 3.2, Supp. S2 |
| T46 | `random_split_combat.py` | ComBat under random ten-fold splits of ABIDE-I | Sec. 2.7, 3.2, Supp. S2 |
| T47 | `split_scheme_comparison.py` | Random splits against leave-one-site-out evaluation in the four cohorts | Sec. 2.6, 3.1, Supp. S7 |
| minimum_sites | `minimum_sites.py` | Minimum-sites formula: `minimum_sites(delta, per_group, correlation)` gives the number of sites for any planned comparison | Sec. 2.5, 3.3, Supp. S7 |
| | `paper_figures.py` | Result figures, read from `outputs/` | |

Supplementary Section S8 lists the criteria fixed before the analyses were run, their outcomes, and the analyses added afterwards. Some scripts record hashes of internal task descriptions (`docs/tasks/`, `AGENTS.md`) that are not part of this repository; remove those file names from the provenance hashes before re-running.

## Data

The cohorts are not redistributed here.

* **ABIDE-I:** Preprocessed Connectomes Project release (CPAC, band-pass filtered, no global signal regression), CC200 time series, expected under `~/datasets_cache/ABIDE_PCP`. Run `python abide_class_pure_sites.py prepare` first; it writes the subject roster that the other scripts read.
* **ABIDE-II:** DCAN derivatives (Gordon parcellation with FreeSurfer subcortical regions, 352 regions; the DCAN filtered time series include global signal regression), downloaded and quality-checked by `abide2_prepare.py` of the companion repository and expected under `~/datasets_cache/ABIDE2_DCAN`. `abide2_replication.py` reads the roster that script writes (`PAPER_A` at the top, by default `~/class-pure-sites/outputs/T14B/stage1/completed.csv`); run `python abide2_replication.py prepare` first.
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

Python 3.12 with the packages in `requirements.txt`. Run the scripts from the repository root; each writes to `outputs/<ID>/`. `python paper_figures.py` redraws the result figures from the summary tables. The drawing code of Fig. 1, the graphical abstract and Supplementary Fig. S5 is not included; Fig. S5 recomputes the same-site null from the held-out score of each participant, and its percentiles are in `outputs/T31/summary_sampling_null.csv` and `outputs/T42/summary_sampling_null.csv`.

## License

MIT (see `LICENSE`).
