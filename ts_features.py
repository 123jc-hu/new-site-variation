"""T24 配准复核、固定掩模特征与跨站点指纹核对。"""

import argparse
import json

import numpy as np
import pandas as pd

from srpbs_features import VERSIONS, fisher_z
from ts_preprocess import DERIVED, KEEP, OUT, ROI_COUNT, T21_DERIVED, TR, runs

# T24 §三，开放版协议表与既有核对。
PROTOCOL_MATCH = {
    "SWA": ("协议一致", "1"), "COI": ("协议一致", "5"),
    "KUT": ("协议一致", "6"), "UTO": ("协议一致", "8"),
    "HUH": ("同扫描仪、协议不同", "2"), "HKH": ("同扫描仪、协议不同", "4"),
    "ATT": ("开放版只有对照，不进入 MDD/SZ", "11–12"),
    "ATV": ("开放版只有对照，不进入 MDD/SZ", "9–10"),
    "KPM": ("开放版没有", ""), "KUS": ("开放版没有", ""),
    "YC1": ("开放版没有", ""), "YC2": ("开放版没有", ""),
}


def kept_roi():
    mask = np.load(T21_DERIVED / "kept_roi.npy")
    assert mask.shape == (ROI_COUNT,) and mask.dtype == bool and mask.sum() == 178
    return mask


def read_qc(rows):
    markers = DERIVED / "done"
    assert {path.stem for path in markers.glob("*.json")} == set(rows.run_id)
    measurements = pd.DataFrame([
        json.loads((markers / f"{run_id}.json").read_text()) for run_id in rows.run_id
    ])
    assert measurements.run_id.equals(rows.run_id) and measurements.site.equals(rows.site)
    assert measurements.tr.eq(TR).all()
    table = rows.drop(columns=["bold_path", "t1_path"]).merge(
        measurements, on=["run_id", "site"], validate="one_to_one"
    )
    assert table.run_id.equals(rows.run_id)
    median = table.groupby("site").epi_corr.transform("median")
    mad = (table.epi_corr - median).abs().groupby(table.site).transform("median")
    table["registration_suspect"] = table.epi_corr.lt(median - 3 * mad)
    table["registration_review"] = ""
    table["registration_note"] = ""
    table["protocol_match"], table["open_protocol"] = zip(*(PROTOCOL_MATCH[site] for site in table.site))
    return table


def assemble_features(table, destination, mode, mask):
    n_edges = mask.sum() * (mask.sum() - 1) // 2
    features = np.full((len(table), n_edges), np.nan, dtype=np.float32)
    for i, row in enumerate(table.itertuples(index=False)):
        if not row.exclude_reason:
            ts = np.load(destination / f"ts_{mode}" / f"{row.run_id}.npy")
            assert ts.shape == (KEEP, ROI_COUNT) and ts.dtype == np.float32
            features[i] = fisher_z(ts, mask)
    return features


def fingerprint(rows, features):
    kept = rows.exclude_reason.eq("").to_numpy()
    standardized = features[kept].astype(np.float64)
    standardized -= standardized.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(standardized, axis=1, keepdims=True)
    assert (norm > 0).all()
    standardized /= norm
    correlations = standardized @ standardized.T
    cohort = rows.loc[kept]
    subject = cohort.subject_id.to_numpy()
    site = cohort.site.to_numpy()
    same_site = site[:, None] == site
    same_subject = subject[:, None] == subject
    assert (~same_site).any(axis=1).all()
    best = np.where(same_site, -np.inf, correlations).argmax(axis=1)
    correct = subject == subject[best]
    left, right = np.triu_indices(len(site), k=1)
    matched, colocated = same_subject[left, right], same_site[left, right]
    corr = correlations[left, right]
    pairs = (~colocated & matched, colocated & ~matched, ~colocated & ~matched)
    records = []
    for name in ("overall", *sorted(rows.site.unique())):
        at_site = np.ones(len(site), dtype=bool) if name == "overall" else site == name
        # Across-site pairs contribute to both endpoint sites and once overall.
        involved = at_site[left] | at_site[right]
        counts = [int((involved & pair).sum()) for pair in pairs]
        values = [float(corr[involved & pair].mean()) if count else np.nan
                  for pair, count in zip(pairs, counts, strict=True)]
        n = int(at_site.sum())
        n_correct = int(correct[at_site].sum())
        records.append(dict(site=name, n_sequences=n, n_correct=n_correct, accuracy=n_correct / n if n else np.nan,
                            same_subject_other_site=values[0], different_subject_same_site=values[1],
                            different_subject_other_site=values[2], n_pairs_same_subject_other_site=counts[0],
                            n_pairs_different_subject_same_site=counts[1], n_pairs_different_subject_other_site=counts[2]))
    return pd.DataFrame(records)


def markdown(headers, values):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *values])


def write_report(table, summary, identified):
    pilot = json.loads((DERIVED / "pilot" / "preprocess_timing.json").read_text())
    full = json.loads((DERIVED / "preprocess_timing.json").read_text())
    inspection = pd.read_csv(OUT / "pilot_review.csv")
    total = identified.iloc[0]
    site_counts = summary.groupby("site", as_index=False)[["total", "kept", "excluded"]].sum()
    zeros = summary.loc[summary.kept.eq(0), ["site", "subject_id"]]
    suspects = table.loc[table.registration_suspect]
    counts = table.exclude_reason.str.get_dummies(sep=";").sum().to_dict()
    pairs = ["same_subject_other_site", "different_subject_same_site", "different_subject_other_site"]
    fp_rows = [[r.site, r.n_sequences, r.n_correct, f"{r.accuracy:.4f}",
                *(f"{getattr(r, column):.4f}" for column in pairs)] for r in identified.itertuples(index=False)]
    text = [
        "# T24 SRPBS 旅行被试预处理",
        f"试点 12 个序列耗时 {pilot['wall_seconds']:.1f} 秒，逐张复核 {len(inspection)} 张 QC 图。"
        f"全量续跑 {full['n'] - full['reused']} 个序列并复用 {full['reused']} 个试点，耗时 {full['wall_seconds']:.1f} 秒。"
        f"两次预处理合计 {(pilot['wall_seconds'] + full['wall_seconds']) / 3600:.2f} 小时。",
        "每个序列固定跳过 4 卷后保留 233 卷，TR 为 2.5 秒。用同会话 T1 逐序列配准。沿用 T21 的 178 ROI 掩模。",
        "## 站点保留数",
        markdown(["站点", "原始序列", "保留", "排除"], list(site_counts.itertuples(index=False, name=None))),
        f"合计保留 {int(summary.kept.sum())} / {len(table)}。站点 × 被试保留数见 `summary_qc_by_site.csv`。"
        "排除原因可以重叠。"
        f"头动 {counts.get('head_motion', 0)}，覆盖 {counts.get('coverage', 0)}，配准 {counts.get('registration', 0)}。",
        "已有序列全部排除的站点 × 被试组合为 "
        + ("、".join(f"{r.site} {r.subject_id}" for r in zeros.itertuples(index=False)) if len(zeros) else "无")
        + "。",
        "## 可疑配准",
        "按站点中位数减 3 倍原始 MAD 标记，逐张检查 EPI 与 T1 的模板轮廓对齐，只排除目视确认失败者。",
        markdown(["序列", "站点", "配准相关", "判断", "观察"], [
            [r.run_id, r.site, f"{r.epi_corr:.4f}", "失败" if r.registration_review == "failed" else "可接受",
             r.registration_note] for r in suspects.itertuples(index=False)
        ]) if len(suspects) else "无可疑序列。",
        "## nogsr 指纹核对",
        "每个保留序列仅在其他站点匹配。相关均值按不同序列的无序对计算。按站点汇总时，跨站点对分别计入两个端点站点。",
        markdown(["站点", "保留", "识别正确", "准确率", "同人跨站点", "异人同站点", "异人跨站点"], fp_rows),
        f"总准确率 {total.accuracy:.4f}。"
        + ("通过 0.60 正确性核对。" if total.accuracy >= .6 else "低于 0.60，停在正确性核对。"),
        "逐序列表和特征的行序相同。排除行在两份特征数组中填充 NaN。"
        "未做场图畸变校正或层间时间校正。",
    ]
    (OUT / "report.md").write_text("\n\n".join(text) + "\n")


def finalize(rows):
    table = pd.read_csv(OUT / "runs.csv", keep_default_na=False)
    assert table.run_id.equals(rows.run_id) and table.site.equals(rows.site)
    review = table.registration_review
    assert set(review[table.registration_suspect]) <= {"acceptable", "failed"}
    assert review[~table.registration_suspect].eq("").all()
    mask = kept_roi()
    coverage = []
    for run_id in table.run_id:
        with np.load(DERIVED / "motion" / f"{run_id}.npz") as record:
            coverage.append(record["coverage"])
    coverage = np.stack(coverage)
    assert coverage.shape == (len(table), ROI_COUNT)
    flags = [table.mean_fd.gt(.3) | table.high_fd_fraction.gt(.2), review.eq("failed"),
             (coverage[:, mask] < .5).any(axis=1)]
    table["exclude_reason"] = [
        ";".join(name for name, matches in zip(("head_motion", "registration", "coverage"), row) if matches)
        for row in zip(*flags, strict=True)
    ]
    table.to_csv(OUT / "runs.csv", index=False)
    for mode in VERSIONS:
        features = assemble_features(table, DERIVED, mode, mask)
        assert np.isfinite(features[table.exclude_reason.eq("")]).all()
        np.save(DERIVED / f"features_{mode}.npy", features)
    summary = table.assign(excluded=table.exclude_reason.ne("")).groupby(["site", "subject_id"], as_index=False).agg(
        total=("run_id", "size"), excluded=("excluded", "sum")
    )
    summary["kept"] = summary.total - summary.excluded
    summary.to_csv(OUT / "summary_qc_by_site.csv", index=False)
    identified = fingerprint(table, np.load(DERIVED / "features_nogsr.npy"))
    identified.to_csv(OUT / "summary_fingerprint.csv", index=False)
    write_report(table, summary, identified)
    print(f"COMPLETE T24 features kept={summary.kept.sum()} fingerprint_accuracy={identified.iloc[0].accuracy:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("review", "finalize"))
    args = parser.parse_args()
    rows = runs()
    if args.phase == "review":
        table = read_qc(rows)
        table.to_csv(OUT / "runs.csv", index=False)
        print(f"COMPLETE T24 registration review list n={len(table)} suspects={table.registration_suspect.sum()}")
    else:
        finalize(rows)


if __name__ == "__main__":
    main()
