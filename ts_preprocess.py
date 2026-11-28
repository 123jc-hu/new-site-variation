"""T24 旅行序列的 T21 配准与 CC200 时间序列。"""

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.signal import clean

from srpbs_preprocess import ATLAS, CACHE, DERIVED as T21_DERIVED
from srpbs_preprocess import ROI_COUNT, SEED, TEMPLATE, ants_image, motion_series, save_qc, template_masks

RAW = CACHE / "SRPBS_TS_raw/SRPBS_TS/sourcedata"
DERIVED = CACHE / "SRPBS_derived/T24"
OUT = Path("outputs/T24")
SPEC = Path("docs/tasks/T24_srpbs_ts_preprocess.md")
TR = 2.5  # T24 §一，JSON 与协议表一致。
DROP = 4
KEEP = 233
N_RUNS = 405
N_SITES = 12
ITK_THREADS = 2
WORKERS = 9
PRODUCTS = {"ts_nogsr": ".npy", "ts_gsr": ".npy", "motion": ".npz", "qc": ".png", "done": ".json"}


def runs():
    records = []
    for directory in sorted(RAW.glob("sub-??")):
        subject = directory.name
        sessions = pd.read_csv(directory / f"{subject}_sessions.tsv", sep="\t").set_index("session_id")
        assert sessions.index.is_unique
        for bold in sorted(directory.glob("ses-*/func/*_bold.nii.gz")):
            session = bold.parents[1]
            site, day, phase, manufacture, coil, scanner = sessions.loc[
                session.name, ["site", "day", "phase", "manufacture", "coil", "scanner"]
            ]
            day = int(day)
            assert session.name == f"ses-site{site}" + (f"d{day}" if site == "ATT" else "")
            assert site == "ATT" or day == 1
            prefix = f"{subject}_{session.name}"
            run = int(bold.name.removeprefix(f"{prefix}_task-rest_run-").removesuffix("_bold.nii.gz"))
            assert bold.name == f"{prefix}_task-rest_run-{run:02}_bold.nii.gz"
            t1, = (session / "anat").glob("*_T1w.nii.gz")
            assert t1.name.startswith(f"{prefix}_")
            records.append(dict(run_id=f"{prefix}_run-{run:02}", subject_id=subject, session_id=session.name,
                                site=site, day=day, run=run, phase=phase, manufacture=manufacture, coil=coil,
                                scanner=scanner, bold_path=bold, t1_path=t1))
    rows = pd.DataFrame(records)
    assert len(rows) == rows.run_id.nunique() == N_RUNS and rows.site.nunique() == N_SITES
    assert set(rows.subject_id) == {f"sub-{i:02}" for i in range(1, 10)}
    return rows


def pilot_runs(rows):
    selected = rows.loc[rows.subject_id.eq("sub-01") & rows.day.eq(1) & rows.run.eq(1)]
    assert len(selected) == selected.site.nunique() == N_SITES
    return selected


def load_bold(path):
    image = nib.load(path)
    n_volumes = image.shape[3]
    data = np.asarray(image.dataobj[..., DROP:DROP + KEEP], dtype=np.float32)
    assert data.shape[3] == KEEP
    return data, image.affine, TR, n_volumes


def preprocess_one(row, destination):
    import ants

    ants.config.set_ants_deterministic(False, seed_value=SEED)
    start = perf_counter()
    sid = row.run_id
    bold, affine, tr, n_volumes = load_bold(row.bold_path)
    grid, brain, white, csf, roi, _, mni = template_masks()
    fixed = ants.image_read(str(TEMPLATE))
    target = ants_image(np.zeros(grid.shape, dtype=np.float32), grid.affine)
    t1 = ants.n4_bias_field_correction(ants.image_read(str(row.t1_path)))
    with TemporaryDirectory(prefix="transforms-", dir=destination) as directory:
        work = Path(directory)
        epi, motion, transforms = motion_series(bold, affine, work)
        affine_fit = ants.registration(t1, epi, type_of_transform="Rigid", aff_metric="mattes",
                                       outprefix=str(work / "epi_"))
        syn = ants.registration(fixed, t1, type_of_transform="SyN",
                                outprefix=str(work / "t1_"))
        chain = syn["fwdtransforms"] + affine_fit["fwdtransforms"]
        composed = ants.apply_transforms(target, epi, chain, compose=str(work / "epi_to_mni_"),
                                         whichtoinvert=[False] * len(chain))
        field = ants_image(np.ones(epi.shape, dtype=np.float32), affine)
        fov = ants.apply_transforms(target, field, [composed], interpolator="nearestNeighbor").numpy() > .5
        atlas_voxels = np.bincount(roi.ravel(), minlength=ROI_COUNT + 1)[1:]
        observed = roi[fov]
        observed_voxels = np.bincount(observed, minlength=ROI_COUNT + 1)[1:]
        coverage = observed_voxels / atlas_voxels

        roi_signal = np.empty((len(transforms), ROI_COUNT))
        signals = np.empty((len(transforms), 3))
        mean_epi = np.zeros(grid.shape, dtype=np.float64)
        for i, transform in enumerate(transforms):
            frame = ants_image(bold[..., i], affine)
            resampled = ants.apply_transforms(target, frame, [composed, transform],
                                              whichtoinvert=[False, False]).numpy()
            mean_epi += resampled
            roi_signal[i] = (np.bincount(observed, weights=resampled[fov], minlength=ROI_COUNT + 1)[1:]
                             / np.maximum(observed_voxels, 1))
            signals[i] = [resampled[mask].mean() for mask in (white, csf, brain)]
        mean_epi /= len(transforms)
        mni_t1 = ants.resample_image_to_target(syn["warpedmovout"], target).numpy()

    difference = np.diff(motion, axis=0, prepend=motion[:1])
    fd = np.abs(difference[:, :3]).sum(axis=1) + 50 * np.abs(difference[:, 3:]).sum(axis=1)
    motion24 = np.column_stack((motion, difference, motion**2, difference**2))
    for mode, count in (("nogsr", 2), ("gsr", 3)):
        # ROI averaging commutes with the linear detrending, regression and filtering.
        regressed = clean(roi_signal, confounds=np.column_stack((motion24, signals[:, :count])),
                          detrend=True, standardize=None, low_pass=.1, high_pass=.01, t_r=tr)
        assert regressed.shape == (KEEP, ROI_COUNT)
        np.save(destination / f"ts_{mode}" / f"{sid}.npy", regressed.astype(np.float32))
    np.savez(destination / "motion" / f"{sid}.npz", motion=motion, fd=fd, coverage=coverage)
    save_qc(destination / "qc" / f"{sid}.png", mean_epi, mni_t1, brain)
    record = dict(run_id=sid, site=row.site, tr=tr, n_volumes=n_volumes,
                  mean_fd=float(fd.mean()), high_fd_fraction=float((fd > .5).mean()),
                  epi_corr=float(np.corrcoef(mean_epi[brain], mni[brain])[0, 1]),
                  seconds=perf_counter() - start,
                  max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    assert np.isfinite(record["epi_corr"])
    marker = destination / "done" / f"{sid}.json"
    pending = marker.with_suffix(".tmp")
    pending.write_text(json.dumps(record) + "\n")
    pending.replace(marker)
    return record


def configuration():
    from srpbs_preprocess import configuration as t21_configuration

    t21 = t21_configuration()
    paths = [SPEC, Path("ts_preprocess.py"), Path("ts_features.py"), Path("tests/test_ts.py"),
             Path("srpbs_preprocess.py"), Path("srpbs_features.py"), TEMPLATE, ATLAS, T21_DERIVED / "kept_roi.npy"]
    return dict(
        task="T24", seed=SEED, tr=TR, drop_initial_volumes=DROP, keep_volumes=KEEP,
        n_sequences=N_RUNS, workers=WORKERS, itk_threads=ITK_THREADS,
        python=platform.python_version(), python_executable=os.sys.executable,
        versions=t21["versions"] | {"joblib": version("joblib"), "matplotlib": version("matplotlib")},
        ants=t21["ants"],
        sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        exclusion=dict(mean_fd_gt_mm=.3, high_fd_gt_mm=.5, high_fd_fraction_gt=.2,
                       suspect_epi_corr_mad_below_site_median=3, exclude_suspects_only_after_visual_confirmation=True,
                       roi_mask_min_coverage=.5, fingerprint_accuracy_gate=.6),
        registration=t21["registration"] | {"epi_affine": "nibabel affine of the 4D NIfTI",
                                            "kept_roi_count": 178, "t1_per_session": "recomputed per sequence"},
    )


def preprocess(selected, destination, reused):
    from joblib import Parallel, delayed, parallel_config

    started = perf_counter()
    print(f"START T24 preprocessing n={len(selected)} reused={reused} workers={WORKERS}", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=WORKERS, return_as="generator_unordered")(
            delayed(preprocess_one)(row, destination) for row in selected.itertuples(index=False)
        )
        for record in results:
            print(f"RUN_DONE T24 site={record['site']} seconds={record['seconds']:.1f}", flush=True)
    seconds = perf_counter() - started
    markers = list((destination / "done").glob("*.json"))
    assert len(markers) == len(selected) + reused
    (destination / "preprocess_timing.json").write_text(json.dumps(
        dict(n=len(markers), reused=reused, wall_seconds=seconds, workers=WORKERS, itk_threads=ITK_THREADS)
    ) + "\n")
    print(f"COMPLETE T24 preprocessing n={len(markers)} seconds={seconds:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "all"))
    args = parser.parse_args()
    rows = runs()
    pilot = pilot_runs(rows)
    destination = DERIVED / "pilot" if args.phase == "pilot" else DERIVED
    for name in PRODUCTS:
        (destination / name).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    config = configuration()
    if args.phase == "pilot":
        (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        preprocess(pilot, destination, reused=0)
        return

    review = pd.read_csv(OUT / "pilot_review.csv")
    assert set(review.run_id) == set(pilot.run_id) and review.registration_review.eq("acceptable").all()
    for name, suffix in PRODUCTS.items():
        for run_id in pilot.run_id:
            filename = f"{run_id}{suffix}"
            shutil.copy2(DERIVED / "pilot" / name / filename, destination / name / filename)
    config["reused_pilot_runs"] = len(pilot)
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    remaining = rows.loc[~rows.run_id.isin(pilot.run_id)]
    preprocess(remaining, destination, reused=len(pilot))


if __name__ == "__main__":
    main()
