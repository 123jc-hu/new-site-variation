"""T21 配准复核、固定质控规则与 Fisher-z 特征。"""
import argparse
import json

import nibabel as nib
import numpy as np
import pandas as pd

from srpbs_preprocess import DERIVED, OUT, RAW, ROI_COUNT, default_affine_source, participants

VERSIONS = ("nogsr", "gsr")


def read_qc(rows):
    records = [json.loads((DERIVED / "done" / f"{sid}.json").read_text()) for sid in rows.participant_id]
    for record in records:
        if "epi_affine_source" not in record:
            # The original completed runs required a common default affine.
            volume = RAW / record["participant_id"] / "rsfmri/vol_005"
            with volume.open("rb") as stream:
                record["epi_affine_source"] = default_affine_source(nib.Nifti1Header.from_fileobj(stream))
    qc = rows[["participant_id", "site", "protocol", "diag"]].merge(
        pd.DataFrame(records), on=["participant_id", "protocol"], validate="one_to_one"
    )
    assert qc.participant_id.equals(rows.participant_id)
    grouped = qc.groupby("protocol").epi_corr
    median = grouped.transform("median")
    mad = (qc.epi_corr - median).abs().groupby(qc.protocol).transform("median")
    qc["registration_suspect"] = qc.epi_corr.lt(median - 3 * mad)
    qc["registration_review"] = ""
    qc["head_motion_exclude"] = qc.mean_fd.gt(.3) | qc.high_fd_fraction.gt(.2)
    return qc


def coverage_qc(qc, coverage):
    failed = qc.registration_review.eq("failed")
    initial_keep = ~(failed | qc.head_motion_exclude)
    rare = coverage < .5
    kept_roi = rare[initial_keep.to_numpy()].mean(axis=0) <= .05
    qc["coverage_exclude"] = initial_keep & rare[:, kept_roi].any(axis=1)
    qc["exclude_reason"] = [
        ";".join(name for name, flag in zip(("head_motion", "registration", "coverage"), flags) if flag)
        for flags in zip(qc.head_motion_exclude, failed, qc.coverage_exclude)
    ]
    return kept_roi


def fisher_z(ts, kept_roi):
    z = ts[:, kept_roi].T.astype(np.float64)
    # A constant time series has no measured connectivity.
    z -= z.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    np.divide(z, norm, out=z, where=norm != 0)
    edge = np.triu_indices(z.shape[0], k=1)
    return np.arctanh(np.clip((z @ z.T)[edge], -.999999, .999999))


def load_feature_rows(out, derived, version):
    rows = pd.read_csv(out / "subjects.csv", keep_default_na=False)
    features = np.load(derived / f"features_{version}.npy", mmap_mode="r")
    assert rows.participant_id.is_unique and len(rows) == len(features)
    assert np.isfinite(features[rows.exclude_reason.eq("")]).all()
    assert np.isnan(features[rows.exclude_reason.ne("")]).all()
    return rows, features


def finalize(rows):
    qc = pd.read_csv(OUT / "qc.csv", keep_default_na=False)
    assert qc.participant_id.equals(rows.participant_id)
    assert set(qc.loc[qc.registration_suspect, "registration_review"]) <= {"acceptable", "failed"}
    assert qc.loc[~qc.registration_suspect, "registration_review"].eq("").all()
    coverage = []
    for sid in rows.participant_id:
        with np.load(DERIVED / "motion" / f"{sid}.npz") as record:
            coverage.append(record["coverage"])
    coverage = np.stack(coverage)
    assert coverage.shape == (len(rows), ROI_COUNT)
    kept_roi = coverage_qc(qc, coverage)
    readonly = rows.assign(mean_fd=qc.mean_fd, exclude_reason=qc.exclude_reason)
    for version in VERSIONS:
        features = np.full((len(rows), int(kept_roi.sum() * (kept_roi.sum() - 1) / 2)), np.nan, dtype=np.float32)
        for i in readonly.index[readonly.exclude_reason.eq("")]:
            ts = np.load(DERIVED / f"ts_{version}" / f"{rows.at[i, 'participant_id']}.npy")
            assert ts.shape == (qc.at[i, "n_volumes"] - 4, ROI_COUNT)
            features[i] = fisher_z(ts, kept_roi)
        np.save(DERIVED / f"features_{version}.npy", features)
    np.save(DERIVED / "kept_roi.npy", kept_roi)
    readonly.to_csv(OUT / "subjects.csv", index=False)
    qc.to_csv(OUT / "qc.csv", index=False)
    aggregate = qc.assign(excluded=qc.exclude_reason.ne("")).groupby(["site", "diag"], as_index=False).agg(
        total=("participant_id", "size"), excluded=("excluded", "sum")
    )
    aggregate["kept"] = aggregate.total - aggregate.excluded
    aggregate.to_csv(OUT / "summary_qc_by_site.csv", index=False)
    assert aggregate.total.sum() == len(rows)
    print(f"COMPLETE T21 features kept={aggregate.kept.sum()} excluded={aggregate.excluded.sum()} roi={kept_roi.sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("review", "finalize"))
    args = parser.parse_args()
    rows = participants()
    if args.phase == "review":
        qc = read_qc(rows)
        qc.to_csv(OUT / "qc.csv", index=False)
        print(f"COMPLETE T21 qc n={len(qc)} registration_suspect={qc.registration_suspect.sum()}")
    else:
        finalize(rows)


if __name__ == "__main__":
    main()
