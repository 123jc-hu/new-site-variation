"""T30 在真实站点人数下复核配对 DeLong 设计方差。"""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

import power_analysis as power
import revision_computations as revision

OUT = Path("outputs/T30")
SPEC = Path("docs/tasks/T30_inclass_calibration.md")
VARIANCES = Path("outputs/T26/summary_tau_diff.csv")
CORRELATIONS = Path("outputs/T28/summary_power_sensitivity.csv")
# 来自 T26 B6 的合并相关校验值，按原报告的三位小数核对。
EXPECTED = {"ABIDE-I": 0.892, "MDD": 0.936, "SZ": 1.018}


def main():
    started = perf_counter()
    panel = power.planning_rows(pd.read_csv(VARIANCES, float_precision="round_trip"))
    original = panel.groupby("cohort").score_correlation.mean()
    updated = (pd.read_csv(CORRELATIONS, float_precision="round_trip")
               .query("tau_source == 'zero'").set_index("cohort").in_class_correlation)
    assert len(panel) == 27 and not panel.duplicated(["cohort", "site"]).any()
    assert original.index.equals(updated.sort_index().index)
    sites = panel[["cohort", "site", "n_case", "n_control", "v"]].copy()
    summary = []
    for source, correlations in (("pooled", original), ("in_class", updated)):
        approx = f"approx_v_{source}"
        ratio = f"ratio_{source}"
        sites[approx] = [power.design_variance(r.n_case, r.n_control, correlations[r.cohort])
                         for r in sites.itertuples(index=False)]
        sites[ratio] = sites[approx] / sites.v
        for cohort, group in sites.groupby("cohort", sort=False):
            values = group[ratio]
            summary.append(dict(cohort=cohort, correlation_source=source, correlation=correlations[cohort],
                                median=values.median(), min=values.min(), max=values.max()))
    result = pd.DataFrame(summary)
    check = result.query("correlation_source == 'pooled'").set_index("cohort")["median"].round(3).to_dict()
    assert check == EXPECTED, check

    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "summary_calibration.csv", index=False)
    sites.to_csv(OUT / "summary_calibration_sites.csv", index=False)
    paths = (SPEC, VARIANCES, CORRELATIONS, Path(__file__), Path(power.__file__), Path(revision.__file__))
    config = dict(seed=power.SEED, repeats=power.DESIGN_REPEATS, design_auc=power.DESIGN_AUC,
                  pooled=original.to_dict(), in_class=updated.to_dict(),
                  expected_pooled_medians=EXPECTED,
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    elapsed = perf_counter() - started
    display = result.rename(columns={"cohort": "队列", "correlation_source": "相关口径",
                                     "correlation": "相关", "median": "中位数", "min": "最小值", "max": "最大值"})
    display["相关口径"] = display["相关口径"].map({"pooled": "合并", "in_class": "类别内"})
    report = [
        "# T30 类别内相关下的设计方差校准",
        "事后描述。沿用 T26 B6，在 27 个真实站点的病例和对照人数下计算近似方差与实测配对 DeLong 方差之比。"
        "类别内相关使用 T28 CSV 的原精度。",
        revision.table(display),
        f"合并相关的中位数按三位小数核对为 0.892、0.936、1.018，与 T26 一致。用时 {elapsed:.2f} 秒。",
    ]
    (OUT / "report.md").write_text("\n\n".join(report) + "\n")
    print(f"T30 完成，{len(sites)} 个站点，{elapsed:.2f} 秒", flush=True)


if __name__ == "__main__":
    main()
