"""图 2a 用：由 T42 主分析（切空间，嵌套选 C）的预测写出 ABIDE-II 各留出站点的站点内 AUC。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pred = pd.read_csv("outputs/T42/predictions.csv", float_precision="round_trip")
pred = pred[pred.representation.eq("R3") & pred.method.eq("M0")]
rows = [dict(cohort="ABIDE-II", site=site, n_case=int(g.label.sum()), n_control=int((1 - g.label).sum()), auc=roc_auc_score(g.label, g.score))
        for site, g in pred.groupby("site")]
out = pd.DataFrame(rows)
cells = pd.read_csv("outputs/T42/summary_cells.csv", float_precision="round_trip").set_index("cell")
assert len(out) == 13 and np.isclose(out.auc.mean(), cells.loc["R3+M0", "mean_within_auc"], atol=1e-12, rtol=0)
out.to_csv("outputs/T42/summary_site_auc.csv", index=False)
