"""T21 逐被试配准、噪声回归与 CC200 时间序列。"""
import argparse
import hashlib
import json
import os
import platform
import resource
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.datasets import load_mni152_brain_mask, load_mni152_gm_template, load_mni152_wm_template
from nilearn.image import resample_to_img
from nilearn.signal import clean
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

CACHE = Path.home() / "datasets_cache"
METADATA = CACHE / "SRPBS_OPEN/SRPBS_OPEN/participants.tsv"
RAW = Path("/var/tmp/srpbs_raw/SRPBS_OPEN/data")
DERIVED = CACHE / "SRPBS_derived/T21"
OUT = Path("outputs/T21")
ATLAS = CACHE / "ADHD200_Athena/train/templates/ADHD200_parcellate_200.nii.gz"
TEMPLATE = Path("/tmp/t21_icbm152/icbm152_2009/mni_icbm152_nlin_sym_09a/mni_icbm152_t1_tal_nlin_sym_09a.nii.gz")
# MRI_protocols_rsMRI.tsv 的 TR (s) 行，原表部分数值使用小数逗号。
TR = {1: 2.5, 2: 2.0, 3: 2.0, 4: 2.7, 5: 2.5, 6: 2.5, 7: 2.0, 8: 2.5,
      9: 2.5, 10: 2.5, 11: 2.5, 12: 2.5, 14: 2.5}
SEED = 0
ROI_COUNT = 190
# T21 §一。COI 有一份 284 卷扫描。
VOLUME_COUNTS = {"SWA": (240,), "COI": (240, 284), "KUT": (240,), "UTO": (240,),
                 "ATT": (240,), "ATV": (240,), "CIN": (240,), "HUH": (143,), "HRC": (143,),
                 "HKH": (107,), "KTT": (177,)}


def participants():
    rows = pd.read_csv(METADATA, sep="\t", usecols=["participant_id", "site", "protocol", "diag", "age", "sex"])
    assert len(rows) == rows.participant_id.nunique() == 1410 and set(rows.protocol) == set(TR)
    return rows.sort_values("participant_id").reset_index(drop=True)


def pilot_subjects(rows):
    return rows.groupby("protocol", sort=True).head(1)


def volume_paths(directory):
    paths = sorted(directory.glob("vol_*"), key=lambda path: int(path.name[4:]))
    assert [int(path.name[4:]) for path in paths] == list(range(1, len(paths) + 1))
    return paths


def read_volume(path):
    return nib.Nifti1Image.from_bytes(path.read_bytes())


def volume_tr(protocol):
    return TR[protocol]


def default_affine_source(header):
    if header["sform_code"] > 0:
        return "sform"
    return "qform" if header["qform_code"] > 0 else "none"


def load_bold(directory, protocol):
    paths = volume_paths(directory)[4:]
    first = read_volume(paths[0])
    data = np.empty((*first.shape, len(paths)), dtype=np.float32)
    qform, _ = first.get_qform(coded=True)
    default_agrees, qform_agrees = True, qform is not None
    for i, path in enumerate(paths):
        image = read_volume(path)
        default_agrees = default_agrees and np.allclose(first.affine, image.affine)
        if qform_agrees:
            current, _ = image.get_qform(coded=True)
            qform_agrees = current is not None and np.allclose(qform, current)
        data[..., i] = image.get_fdata(dtype=np.float32)
    if default_agrees:
        affine, source = first.affine, default_affine_source(first.header)
    else:
        assert qform_agrees, f"Inconsistent EPI affines and no common coded qform: {directory}"
        affine, source = qform, "qform"
    return data, affine, volume_tr(protocol), source


def ants_image(data, affine):
    import ants

    lps = np.diag([-1, -1, 1, 1]) @ affine
    axes = lps[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    return ants.from_numpy(np.asarray(data, dtype=np.float32), origin=tuple(lps[:3, 3]),
                           spacing=tuple(spacing), direction=axes / spacing)


def template_masks():
    grid = load_mni152_brain_mask(resolution=3)
    brain = np.asarray(grid.dataobj, dtype=bool)
    gm = load_mni152_gm_template(resolution=3)
    wm = load_mni152_wm_template(resolution=3)
    assert gm.shape == wm.shape == grid.shape and np.allclose(gm.affine, grid.affine)
    assert np.allclose(wm.affine, grid.affine)
    g, w = np.asarray(gm.dataobj), np.asarray(wm.dataobj)
    white = binary_erosion(w > .9, iterations=1)
    csf = binary_erosion(brain & (g < .1) & (w < .1), iterations=1)
    assert csf.sum() >= 20, f"CSF mask has only {csf.sum()} voxels"
    atlas = resample_to_img(nib.load(ATLAS), grid, interpolation="nearest").get_fdata().astype(np.int32)
    labels = np.unique(atlas[atlas != 0])
    assert len(labels) == ROI_COUNT
    roi = np.zeros(atlas.shape, dtype=np.int32)
    roi[atlas != 0] = np.searchsorted(labels, atlas[atlas != 0]) + 1
    mni = resample_to_img(nib.load(TEMPLATE), grid, interpolation="linear").get_fdata(dtype=np.float32)
    return grid, brain, white, csf, roi, labels, mni


def motion_transform_params(path, center):
    import ants

    transform = ants.read_transform(path)
    matrix = transform.parameters[:9].reshape(3, 3)
    pivot = transform.fixed_parameters[:3]
    offset = (matrix - np.eye(3)) @ (center - pivot) + transform.parameters[9:]
    angles = Rotation.from_matrix(matrix).as_euler("xyz")
    return np.r_[offset, angles]


def motion_series(data, affine, work):
    import ants

    mean = ants_image(data.mean(axis=3), affine)
    center = np.asarray(mean.origin) + mean.direction @ (
        np.asarray(mean.spacing) * (np.asarray(mean.shape) - 1) / 2
    )
    corrected_sum = np.zeros(mean.shape, dtype=np.float64)
    motion, transforms = [], []
    for i in range(data.shape[3]):
        frame = ants_image(data[..., i], affine)
        fitted = ants.registration(mean, frame, type_of_transform="BOLDRigid", initial_transform="Identity",
                                   aff_metric="mattes", outprefix=str(work / f"vol{i:03d}_"))
        path, = fitted["fwdtransforms"]
        transforms.append(path)
        motion.append(motion_transform_params(path, center))
        corrected_sum += fitted["warpedmovout"].numpy()
    return ants_image(corrected_sum / data.shape[3], affine), np.asarray(motion), transforms


def save_qc(path, epi, t1, brain):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    center = np.argwhere(brain).mean(axis=0).round().astype(int)
    for images, image, name in zip(axes, (epi, t1), ("Mean EPI", "T1")):
        lo, hi = np.percentile(image[brain], [2, 98])
        for axis, ax in enumerate(images):
            ax.imshow(np.take(image, center[axis], axis=axis).T, origin="lower", cmap="gray",
                      vmin=lo, vmax=hi)
            ax.contour(np.take(brain, center[axis], axis=axis).T, [.5], colors="deepskyblue", linewidths=.65)
            ax.axis("off")
        images[0].set_title(name, loc="left")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def preprocess_one(participant, destination):
    import ants

    ants.config.set_ants_deterministic(False, seed_value=SEED)
    start = perf_counter()
    sid = participant.participant_id
    acquisition = RAW / sid
    bold, affine, tr, affine_source = load_bold(acquisition / "rsfmri", participant.protocol)
    assert bold.shape[3] + 4 in VOLUME_COUNTS[participant.site]
    grid, brain, white, csf, roi, _, mni = template_masks()
    fixed = ants.image_read(str(TEMPLATE))
    target = ants_image(np.zeros(grid.shape, dtype=np.float32), grid.affine)
    t1 = ants.n4_bias_field_correction(ants.image_read(str(acquisition / "t1/defaced_mprage.nii")))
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
        np.save(destination / f"ts_{mode}" / f"{sid}.npy", regressed.astype(np.float32))
    np.savez(destination / "motion" / f"{sid}.npz", motion=motion, fd=fd, coverage=coverage)
    save_qc(destination / "qc" / f"{sid}.png", mean_epi, mni_t1, brain)
    record = dict(participant_id=sid, protocol=participant.protocol, tr=tr, n_volumes=len(fd) + 4,
                  epi_affine_source=affine_source,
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
    paths = [Path("docs/tasks/T21_srpbs_preprocess_signal.md"), Path("srpbs_preprocess.py"),
             Path("srpbs_features.py"), Path("srpbs_signal.py"), Path("tests/test_srpbs.py"), TEMPLATE, ATLAS]
    return dict(
        task="T21", seed=SEED, python=platform.python_version(), python_executable=os.sys.executable,
        versions={name: version(name) for name in ("antspyx", "nilearn", "nibabel", "numpy", "pandas", "scikit-learn",
                                                  "scipy", "statsmodels", "webcolors")},
        # Verified locally via the ANTsPy library entry point antsRegistration --version.
        ants="v2.5.1.post95-g2236a75", tr=TR,
        sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        exclusion=dict(mean_fd_gt_mm=.3, high_fd_gt_mm=.5, high_fd_fraction_gt=.2,
                       suspect_epi_corr_mad_below_median=3, exclude_suspects_only_after_visual_confirmation=True,
                       roi_mask_min_coverage=.5, global_roi_exclude_fraction_gt=.05),
        registration=dict(t1="N4, SyN", epi_to_t1="Rigid, Mattes mutual information",
                          motion="BOLDRigid, mean EPI, identity initialization", grid_mm=3,
                          epi_affine="nibabel default if consistent, otherwise a common coded qform",
                          roi_count=ROI_COUNT, drop_initial_volumes=4, high_pass=.01, low_pass=.1),
    )


def run(selected, destination, workers, reused=0):
    from joblib import Parallel, delayed, parallel_config

    start = perf_counter()
    for name in ("ts_nogsr", "ts_gsr", "motion", "qc", "done"):
        (destination / name).mkdir(parents=True, exist_ok=True)
    print(f"START T21 preprocessing n={len(selected)} reused={reused} workers={workers}", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(preprocess_one)(row, destination) for row in selected.itertuples(index=False)
        )
        for record in results:
            print(f"SUBJECT_DONE protocol={record['protocol']} seconds={record['seconds']:.1f}", flush=True)
    seconds = perf_counter() - start
    (destination / "preprocess_timing.json").write_text(json.dumps(
        dict(n=len(selected) + reused, reused=reused, wall_seconds=seconds, workers=workers, itk_threads=2)
    ) + "\n")
    print(f"COMPLETE T21 preprocessing n={len(selected)} seconds={seconds:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "all", "resume"))
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    rows = participants()
    selected = pilot_subjects(rows) if args.phase == "pilot" else rows
    if args.subjects:
        selected = rows.set_index("participant_id", drop=False).loc[args.subjects]
    destination = DERIVED / "pilot" if args.phase == "pilot" else DERIVED
    reused = 0
    if args.phase != "pilot":
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "config.json"
        config = configuration()
        if args.phase == "resume":
            completed = {p.stem for p in (destination / "done").glob("*.json")}
            assert completed <= set(rows.participant_id)
            selected = selected.loc[~selected.participant_id.isin(completed)]
            reused = len(completed)
            config["resume"] = {"reused": reused, "scheduled": len(selected), "previous": json.loads(path.read_text())}
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    run(selected, destination, args.workers, reused=reused)


if __name__ == "__main__":
    main()
