"""T23 的共享数据、划分和已发表模型训练入口。"""
import argparse
import fcntl
import hashlib
import json
import pickle
import platform
import random
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from representation_factorial import ABIDE_TIMESERIES, SRPBS_DERIVED, cohort_table

OUT = Path("outputs/T23")
SPEC = Path("docs/tasks/T23_published_methods_loso_benchmark.md")
EXTERNAL = Path.home() / "code_ext/T23"
REPOSITORIES = {
    "BrainNetCNN": "BrainNetworkTransformer",
    "BNT": "BrainNetworkTransformer",
    "BrainGNN": "BrainGNN_Pytorch",
    "BrainOOD": "BrainOOD",
    "DeCI": "DeCI",
}
T22_PREDICTIONS = Path("outputs/T22/predictions.csv")
COHORTS = {"ABIDE-I": "pcp", "MDD": "nogsr", "SZ": "nogsr"}
SEEDS = (0, 1, 2)
STAGE1_SEEDS = tuple(range(5))
STAGE2_ORDER = ("DeCI", "BNT", "BrainNetCNN", "BrainOOD")
STAGE2_BUDGET_SECONDS = 16 * 3600
STAGE2_WORKERS = {"DeCI": 3, "BNT": 3, "BrainNetCNN": 3, "BrainOOD": 1}
THROUGHPUT_EPOCHS = {"DeCI": 50, "BNT": 60, "BrainNetCNN": 12, "BrainOOD": 3}
BNT_MODELS = {"BrainNetCNN": "brainnetcnn", "BNT": "bnt"}
AVAILABLE_STAGE1 = tuple(REPOSITORIES)
AUTHOR_ABIDE = Path.home() / "datasets_cache/T23/author_abide.npy"
# Computed from the raw lengths of the T22-matched cohorts.
PADDED_SITES = {"ABIDE-I": ("MAX_MUN", "OHSU", "UCLA"), "MDD": ("HKH",), "SZ": ()}
SUPPLEMENTED_PACKAGES = ("antlr4-python3-runtime", "omegaconf", "psutil",
                         "torch-geometric", "torch-scatter", "torch-sparse", "xxhash",
                         "munch", "ruamel-yaml", "typed-argument-parser", "docstring-parser")


def t22_reference(cohort, rep):
    scores = pd.read_csv(T22_PREDICTIONS, float_precision="round_trip")
    match = scores.cohort.eq(cohort) & scores.variant.eq(COHORTS[cohort])
    rows = scores.loc[match & scores.method.eq("M0") & scores.representation.eq(rep)]
    assert rows.subject_id.is_unique
    return rows[["subject_id", "site", "label", "score"]]


def benchmark_rows(cohort):
    rows = cohort_table(cohort)
    for rep in ("R1", "R3"):
        ref = t22_reference(cohort, rep).set_index("subject_id")
        assert set(ref.index) == set(rows.subject_id)
        aligned = ref.loc[rows.subject_id]
        np.testing.assert_array_equal(rows.site, aligned.site)
        np.testing.assert_array_equal(rows.label, aligned.label)
    return rows


def read_series(cohort, rows):
    if cohort == "ABIDE-I":
        return [np.loadtxt(ABIDE_TIMESERIES / f"{sid}_rois_cc200.1D", skiprows=1) for sid in rows.subject_id]
    keep = np.load(SRPBS_DERIVED / "kept_roi.npy")
    return [np.load(SRPBS_DERIVED / "ts_nogsr" / f"{sid}.npy")[:, keep] for sid in rows.subject_id]


def pearson(ts):
    retained = np.ptp(ts, axis=0) != 0
    corr = np.zeros((ts.shape[1], ts.shape[1]), dtype=np.float32)
    corr[np.ix_(retained, retained)] = np.corrcoef(ts[:, retained], rowvar=False)
    return corr


def loso_split(rows, held_site):
    held = rows.site.eq(held_site).to_numpy()
    pool, test = np.flatnonzero(~held), np.flatnonzero(held)
    strata = rows.loc[pool, "site"] + ":" + rows.loc[pool, "label"].astype(str)
    train, valid = next(StratifiedShuffleSplit(n_splits=1, test_size=.20, random_state=0).split(pool, strata))
    return pool[train], pool[valid], test


def validate_split(rows, train, valid, test):
    combined = np.r_[train, valid, test]
    assert len(combined) == len(rows) and np.array_equal(np.sort(combined), np.arange(len(rows)))
    assert all(rows.loc[part, "label"].nunique() == 2 for part in (train, valid, test))


def bnt_features(matrices):
    if matrices.shape[-1] == 178:
        return np.pad(matrices, ((0, 0), (0, 0), (0, 2)))
    return matrices


def bnt_config(method, n_roi, n_train, batch_size=16):
    from omegaconf import OmegaConf

    conf = EXTERNAL / "BrainNetworkTransformer/source/conf"
    cfg = OmegaConf.create({
        "dataset": OmegaConf.load(conf / "dataset/ABIDE.yaml"),
        "model": OmegaConf.load(conf / "model" / f"{BNT_MODELS[method]}.yaml"),
        "optimizer": OmegaConf.load(conf / "optimizer/adam.yaml"),
        "training": OmegaConf.load(conf / "training/basic_training.yaml"),
        "preprocess": OmegaConf.load(conf / "preprocess/mixup.yaml"),
        "datasz": OmegaConf.load(conf / "datasz/100p.yaml"),
    })
    cfg.dataset.node_sz = n_roi
    cfg.dataset.node_feature_sz = 180 if method == "BNT" and n_roi == 178 else n_roi
    cfg.dataset.batch_size = batch_size
    cfg.steps_per_epoch = (n_train - 1) // cfg.dataset.batch_size + 1
    cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs
    return cfg


def paper_bnt_split(rows, seed):
    n = len(rows)
    train_size, valid_size = int(.7 * n), int(.1 * n)
    train, rest = next(StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=seed)
                       .split(rows, rows.site))
    valid, test = next(StratifiedShuffleSplit(n_splits=1, train_size=valid_size, random_state=seed)
                       .split(rest, rows.site.iloc[rest]))
    return train, rest[valid], rest[test]


def author_abide():
    class NumpyArrays(pickle.Unpickler):
        def find_class(self, module, name):
            numpy_classes = {("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
                             ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                             ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                             ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
                             ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar}
            return numpy_classes[module, name]

    # The official standalone .npy wraps a dictionary of NumPy arrays.
    with AUTHOR_ABIDE.open("rb") as source:
        assert np.lib.format.read_magic(source) == (1, 0)
        shape, _, dtype = np.lib.format.read_array_header_1_0(source)
        assert shape == () and dtype.hasobject
        data = NumpyArrays(source, encoding="latin1").load().item()
    corr = np.asarray(data["corr"], dtype=np.float32)
    label = np.asarray(data["label"]).reshape(-1)
    site = np.asarray(data["site"]).reshape(-1).astype(str)
    assert corr.shape[1:] == (200, 200) and len(corr) == len(label) == len(site)
    assert set(label) == {0, 1} and np.isfinite(corr).all()
    return pd.DataFrame(dict(subject_id=np.arange(len(corr)), site=site, label=label.astype(int))), corr


def native_bnt_split(rows, cfg):
    import torch
    from source.dataset.dataloader import init_stratified_dataloader

    # Only the original loader's index assignment is needed here.
    ids = torch.arange(len(rows)).reshape(-1, 1)
    label = torch.from_numpy(rows.label.to_numpy(copy=True))
    readers = init_stratified_dataloader(cfg, ids, ids, label, rows.site.to_numpy())
    split = tuple(loader.dataset.tensors[0].flatten().numpy() for loader in readers)
    validate_split(rows, *split)
    return split


def train_bnt(method, rows, matrices, split, seed, log_file, probe=False, *, batch_size=16, site_validation=False):
    import torch
    from source.components import lr_scheduler_factory, optimizers_factory
    from source.models import model_factory
    from source.utils import continus_mixup_data

    train, valid, test = split
    validate_split(rows, train, valid, test)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = bnt_config(method, matrices.shape[1], len(train), batch_size)
    x = torch.from_numpy(bnt_features(matrices) if method == "BNT" else matrices)
    assert x.shape[-1] == cfg.dataset.node_feature_sz
    y = torch.nn.functional.one_hot(torch.from_numpy(rows.label.to_numpy(copy=True)), 2).float()

    def batches(part, training):
        return torch.utils.data.DataLoader(
            torch.utils.data.Subset(torch.utils.data.TensorDataset(x, y), part.tolist()),
            batch_size=cfg.dataset.batch_size, shuffle=training,
            drop_last=cfg.dataset.drop_last if training else False,
        )

    train_batches = batches(train, True)
    val_batches = batches(valid, False)
    model = model_factory(cfg)
    optimizer, = optimizers_factory(model, cfg.optimizer)
    scheduler, = lr_scheduler_factory(cfg.optimizer, cfg)
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")

    def scores(batches):
        output = []
        model.eval()
        with torch.inference_mode():
            for corr, _ in batches:
                logits = model(None, corr.cuda())
                output.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        return np.concatenate(output)

    best, step = -np.inf, 0
    epochs = int(probe) if probe else cfg.training.epochs
    started = perf_counter()
    with log_file.open("x") as log:
        log.write("epoch,train_loss,validation_auc\n")
        for epoch in range(1, epochs + 1):
            loss_sum = 0.
            model.train()
            for corr, target in train_batches:
                step += 1
                scheduler.update(optimizer, step)
                corr, target = continus_mixup_data(corr.cuda(), y=target.cuda())
                prediction = model(None, corr)
                loss = criterion(prediction, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach().item()
            auc = validation_auc(rows.iloc[valid], scores(val_batches), site_validation)
            log.write(f"{epoch},{loss_sum},{auc}\n")
            log.flush()
            if auc > best:
                best, best_epoch = auc, epoch
                state = deepcopy(model.state_dict())
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if probe:
        return None, dict(seconds=elapsed, epochs=cfg.training.epochs, measured_epochs=epochs,
                          estimate_seconds=elapsed * cfg.training.epochs / epochs)
    model.load_state_dict(state)
    result = scores(batches(test, False))
    assert np.isfinite(result).all()
    return result, dict(seconds=elapsed, best_epoch=best_epoch, validation_auc=best, epochs=epochs)


def braingnn_graphs(rows, series):
    import torch
    from nilearn.connectome import ConnectivityMeasure
    from torch_geometric.data import Data

    pos = torch.eye(series[0].shape[1])
    graphs = []
    for label, ts in zip(rows.label, series, strict=True):
        partial = ConnectivityMeasure(kind="partial correlation").fit_transform([ts])[0]
        weights = np.abs(np.arctanh(np.clip(partial, -.999999, .999999))).astype(np.float32)
        np.fill_diagonal(weights, 0)
        index = np.nonzero(weights)
        corr = ConnectivityMeasure(kind="correlation").fit_transform([ts])[0]
        features = np.arctanh(np.clip(corr, -.999999, .999999)).astype(np.float32)
        np.fill_diagonal(features, 0)
        graphs.append(Data(x=torch.from_numpy(features), pos=pos, y=torch.tensor([label]),
                           edge_index=torch.from_numpy(np.stack(index)),
                           edge_attr=torch.from_numpy(weights[index]).reshape(-1, 1)))
    return graphs


def validation_auc(rows, scores, site_validation):
    if site_validation:
        return np.mean([roc_auc_score(group.label, group.score)
                        for _, group in rows.assign(score=scores).groupby("site")])
    return roc_auc_score(rows.label, scores)


def deci_input(series):
    block = np.zeros((len(series), 120, series[0].shape[1]), dtype=np.float32)
    for subject, raw in enumerate(series):
        frames = min(120, len(raw))
        block[subject, :frames] = raw[:frames]
    return block


def deci_training(rows, matrices, split, seed, log_file, probe, site_validation=False):
    import torch
    from models.DeCI import Model

    train, valid, test = split
    torch.manual_seed(seed)
    cfg = SimpleNamespace(use_norm=True, seq_len=120, channel=matrices.shape[2],
                          d_model=64, dropout=.2, layer=1, classes=2)
    model = Model(cfg).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    x = torch.from_numpy(matrices)
    # Give the author model one target of shape (1,) per subject, matching its scalar output.
    y = torch.from_numpy(rows.label.to_numpy(dtype=np.float32, copy=True)).reshape(-1, 1)
    dataset = torch.utils.data.TensorDataset(x, y)

    def loader(indices, shuffle=False):
        return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices.tolist()),
                                           batch_size=16, shuffle=shuffle)

    def scores(batches):
        model.eval()
        with torch.inference_mode():
            probs = torch.cat([model(src.cuda()).flatten() for src, _ in batches])
            return torch.logit(probs, eps=1e-7).cpu().numpy()

    train_batches, valid_batches = loader(train, True), loader(valid)
    best, epochs = -np.inf, int(probe) if probe else 50
    started = perf_counter()
    with log_file.open("x") as log:
        log.write("epoch,train_loss,validation,validation_auc\n")
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for src, target in train_batches:
                prediction = model(src.cuda())
                target = target.cuda()
                assert prediction.shape == target.shape
                loss = torch.nn.functional.mse_loss(prediction, target)
                # The release accumulates gradients across optimizer steps.
                loss.backward()
                optimizer.step()
                losses.append(loss.detach().item())
            val_score = scores(valid_batches)
            val_auc = validation_auc(rows.iloc[valid], val_score, site_validation)
            selection = val_auc if site_validation else np.mean((val_score > 0) == rows.label.iloc[valid])
            log.write(f"{epoch},{np.mean(losses)},{selection},{val_auc}\n")
            log.flush()
            if selection >= best:
                best, best_epoch = selection, epoch
                state = deepcopy(model.state_dict())
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if probe:
        return None, dict(seconds=elapsed, epochs=50, measured_epochs=epochs, estimate_seconds=elapsed * 50 / epochs)
    model.load_state_dict(state)
    return scores(loader(test)), dict(seconds=elapsed, epochs=epochs, best_epoch=best_epoch, selection_score=float(best))


def brainood_splits(rows, seed):
    # The released ABIDE validation fold takes the entire test partition of these ranked partner folds.
    partners = (4, 9, 6, 0, 2, 6, 5, 1, 4, 5)
    site_sizes = rows.groupby("site", sort=True).size().sort_values(kind="stable")
    ood_sites = list(site_sizes.index[:10])
    id_rows = np.flatnonzero(~rows.site.isin(ood_sites))
    tests = []
    for fold, site in enumerate(ood_sites):
        ood = np.flatnonzero(rows.site.eq(site))
        size = len(rows) // 10 + (fold < len(rows) % 10) - len(ood)
        if fold < 9:
            strata = rows.site.iloc[id_rows] + ":" + rows.label.iloc[id_rows].astype(str)
            chosen, rest = next(StratifiedShuffleSplit(n_splits=1, train_size=size, random_state=seed + fold)
                                .split(id_rows, strata))
        else:
            chosen, rest = np.arange(len(id_rows)), np.array([], dtype=int)
        tests.append(np.r_[ood, id_rows[chosen]])
        id_rows = id_rows[rest]
    for fold, test in enumerate(tests):
        valid = tests[partners[fold]]
        train = np.setdiff1d(np.arange(len(rows)), np.r_[valid, test])
        yield train, valid, test, ood_sites[partners[fold]]


def brainood_graphs(rows, matrices):
    import torch
    from torch_geometric.data import Data

    n_roi = matrices.shape[1]
    edges = ~np.eye(n_roi, dtype=bool)
    domains = pd.factorize(rows.site, sort=True)[0]
    graphs = []
    for corr, label, domain in zip(matrices, rows.label, domains, strict=True):
        off_diag = corr[edges]
        cut = np.partition(off_diag, int(.8 * len(off_diag)))[int(.8 * len(off_diag))]
        index = np.stack(np.nonzero(edges & (np.abs(corr) >= cut)))
        y = torch.nn.functional.one_hot(torch.tensor([label]), 2).float()
        graphs.append(Data(x=torch.from_numpy(corr), y=y, edge_index=torch.from_numpy(index),
                           env_id=int(domain), domain=int(domain)))
    np.testing.assert_array_equal([g.y.argmax().item() for g in graphs], rows.label)
    return graphs


def brainood_training(rows, graphs, split, seed, log_file, probe, site_validation=False, ood_valid=None):
    import torch
    from GOOD.networks.models.GDGMT import GDGMTvGIN
    from GOOD.ood_algorithms.algorithms.BrainOOD import BrainOOD
    from GOOD.utils.initial import reset_random_seed
    from GOOD.utils.metric import Metric
    from munch import munchify
    from omegaconf import OmegaConf
    from torch_geometric.loader import DataLoader

    configs = EXTERNAL / "BrainOOD/configs/GOOD_configs"
    chain = ["base.yaml", "GOODABIDE/base.yaml", "GOODABIDE/site/base.yaml",
             "GOODABIDE/site/concept/base.yaml", "GOODABIDE/site/concept/BrainOOD.yaml"]
    cfg = munchify(OmegaConf.to_container(OmegaConf.merge(*[OmegaConf.load(configs / name) for name in chain])))
    cfg.random_seed = seed
    cfg.dataset.update(dataset_type="brain", dim_node=graphs[0].num_node_features, dim_edge=0,
                       num_classes=2, num_envs=rows.site.nunique())
    cfg.model.model_level = "graph"
    cfg.metric = Metric()
    cfg.metric.set_loss_func("Binary classification")
    cfg.train.stage_stones.append(100000)  # Applied by the released config reader.
    reset_random_seed(cfg)
    train, valid, test = split
    model = GDGMTvGIN(cfg).cuda()
    cfg.device = next(model.parameters()).device
    objective = BrainOOD(cfg)
    objective.set_up(model, cfg)
    train_batches = DataLoader([graphs[i] for i in train], batch_size=cfg.train.train_bs, shuffle=True)
    val_batches = DataLoader([graphs[i] for i in valid], batch_size=cfg.train.val_bs)

    def scores(batches):
        model.eval()
        with torch.no_grad():
            raws = torch.cat([model(data=batch.cuda(), edge_weight=None, ood_algorithm=objective)[0]
                              for batch in batches])
            return (raws[:, 1] - raws[:, 0]).cpu().numpy()

    best, epochs = -np.inf, int(probe) if probe else cfg.train.max_epoch
    started = perf_counter()
    with log_file.open("x") as log:
        log.write("epoch,train_loss,validation,validation_auc\n")
        for epoch in range(epochs):
            cfg.train.epoch = epoch
            objective.stage_control(cfg)
            model.train()
            losses = []
            for batch in train_batches:
                batch = batch.cuda()
                objective.optimizer.zero_grad()
                raw = objective.output_postprocess(model(data=batch, edge_weight=None, ood_algorithm=objective))
                mask = torch.ones_like(batch.y, dtype=torch.bool)
                loss = objective.loss_calculate(raw, batch.y, mask, None, cfg)
                loss = objective.loss_postprocess(loss, batch, mask, cfg)
                objective.backward(loss)
                losses.append(loss.detach().item())
            logits = scores(val_batches)
            reference = rows.iloc[valid]
            val_auc = validation_auc(reference, logits, site_validation)
            ood = reference.site.eq(ood_valid).to_numpy()
            selection = val_auc if site_validation else np.mean((logits[ood] > 0) == reference.label.to_numpy()[ood])
            log.write(f"{epoch + 1},{np.mean(losses)},{selection},{val_auc}\n")
            log.flush()
            if selection > best:
                best, best_epoch = selection, epoch + 1
                state = deepcopy(model.state_dict())
            objective.scheduler.step()
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if probe:
        return None, dict(seconds=elapsed, epochs=cfg.train.max_epoch, measured_epochs=epochs,
                          estimate_seconds=elapsed * cfg.train.max_epoch / epochs)
    model.load_state_dict(state)
    test_batches = DataLoader([graphs[i] for i in test], batch_size=cfg.train.test_bs)
    return scores(test_batches), dict(seconds=elapsed, epochs=epochs, best_epoch=best_epoch, selection_score=float(best))


def train_braingnn(rows, graphs, split, log_file, probe, seed, site_validation=False):
    import torch
    import torch.nn.functional as functional
    from net.braingnn import Network
    from torch_geometric.loader import DataLoader

    train, valid, test = split
    torch.manual_seed(seed)
    n_roi = graphs[0].num_nodes
    model = Network(n_roi, .5, 2, R=n_roi).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=.5)
    train_batches = DataLoader([graphs[i] for i in train], batch_size=100, shuffle=True)
    val_batches = DataLoader([graphs[i] for i in valid], batch_size=100)

    def topk_loss(score):
        ordered = score.sort(dim=1).values
        half = int(ordered.size(1) * .5)
        return -torch.log(ordered[:, -half:] + 1e-10).mean() - torch.log(1 - ordered[:, :half] + 1e-10).mean()

    def loss(outputs, labels):
        pred, w1, w2, s1, s2 = outputs
        consistency = 0.
        for label in range(2):
            score = torch.sigmoid(s1[labels == label])
            if len(score):
                laplacian = torch.eye(len(score), device=score.device) * len(score) - 1
                consistency += torch.trace(score.T @ laplacian @ score) / len(score)**2
        return (functional.nll_loss(pred, labels) + 0 * (torch.norm(w1, p=2) - 1)**2
                + 0 * (torch.norm(w2, p=2) - 1)**2
                + .1 * topk_loss(s1) + .1 * topk_loss(s2) + .1 * consistency)

    def forward(batch):
        return model(batch.x, batch.edge_index, batch.batch, batch.edge_attr, batch.pos)

    best, epochs = -np.inf, 1 if probe else 100
    started = perf_counter()
    with log_file.open("x") as log:
        log.write("epoch,train_loss,train_auc,validation_loss,validation_auc\n")
        for epoch in range(epochs):
            # The original program advances StepLR at the start of each epoch.
            scheduler.step()
            model.train()
            train_loss = 0.
            for batch in train_batches:
                batch = batch.cuda()
                optimizer.zero_grad()
                objective = loss(forward(batch), batch.y)
                objective.backward()
                optimizer.step()
                train_loss += objective.detach().item() * batch.num_graphs
            model.eval()
            val_loss = 0.
            train_scores, train_labels, val_scores = [], [], []
            with torch.inference_mode():
                if not site_validation:
                    for batch in train_batches:
                        batch = batch.cuda()
                        out = forward(batch)[0]
                        train_scores.extend((out[:, 1] - out[:, 0]).cpu().numpy())
                        train_labels.extend(batch.y.cpu().numpy())
                for batch in val_batches:
                    batch = batch.cuda()
                    outputs = forward(batch)
                    val_loss += loss(outputs, batch.y).item() * batch.num_graphs
                    out = outputs[0]
                    val_scores.extend((out[:, 1] - out[:, 0]).cpu().numpy())
            val_loss /= len(valid)
            train_auc = "" if site_validation else roc_auc_score(train_labels, train_scores)
            val_auc = validation_auc(rows.iloc[valid], val_scores, site_validation)
            log.write(f"{epoch + 1},{train_loss / len(train)},{train_auc},{val_loss},{val_auc}\n")
            log.flush()
            selection = val_auc if site_validation else -val_loss
            if (site_validation or epoch > 5) and selection > best:
                best, best_epoch = selection, epoch + 1
                state = deepcopy(model.state_dict())
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if probe:
        return None, dict(seconds=elapsed, epochs=100, estimate_seconds=elapsed * 100)
    model.load_state_dict(state)
    test_batches = DataLoader([graphs[i] for i in test], batch_size=100)
    with torch.inference_mode():
        out = [forward(batch.cuda())[0].cpu().numpy() for batch in test_batches]
    scores = np.concatenate(out)
    score = scores[:, 1] - scores[:, 0]
    assert np.isfinite(score).all()
    return score, dict(seconds=elapsed, selection_score=best, best_epoch=best_epoch, epochs=epochs,
                       accuracy=float(np.mean(scores.argmax(axis=1) == rows.label.iloc[test])))


def config():
    import packaging
    import requests

    versions = {item.metadata["Name"].lower().replace("_", "-").replace(".", "-"): item.version
                for item in distributions()}
    # Conda and pip can leave two metadata records for one import.
    versions.update(packaging=packaging.__version__, requests=requests.__version__)
    with AUTHOR_ABIDE.open("rb") as source:
        author_hash = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "task": "T23", "revision": 2, "python": platform.python_version(), "seeds": list(SEEDS), "split_seed": 0,
        "stage1_seeds": {method: [0] if method == "BrainOOD" else list(STAGE1_SEEDS) for method in AVAILABLE_STAGE1},
        "stage2_method_order": STAGE2_ORDER,
        "stage2_budget_seconds": STAGE2_BUDGET_SECONDS,
        "stage2_workers": STAGE2_WORKERS,
        "srpbs_bnt": {"nodes": 178, "input_features": 180, "attention_heads": 4},
        "throughput_epochs": THROUGHPUT_EPOCHS,
        "author_abide": {"path": str(AUTHOR_ABIDE), "sha256": author_hash, "subjects": 1009,
                         "cases": 516, "site_field_values": 19},
        "stage1_runs": {
            "BrainNetCNN": {"batch_size": 16, "epochs": 200, "selection": "validation AUROC"},
            "BNT": {"batch_size": 64, "epochs": 200, "selection": "validation AUROC",
                    "split": [.7, .1, .2], "datasets": ["local", "author"]},
            "BrainGNN": {"batch_size": 100, "epochs": 100, "selection": "validation total loss after epoch 6"},
            "BrainOOD": {"batch_size": 64, "epochs": 50, "folds": 10, "adaptation": "local CC200 site groups"},
            "DeCI": {"batch_size": 16, "epochs": 50, "folds": 5, "adaptation": "120 frames with right zero padding"},
        },
        "deci_padded_sites": PADDED_SITES,
        "subjects": {cohort: len(benchmark_rows(cohort)) for cohort in COHORTS},
        "repositories": {method: {"directory": str(EXTERNAL / repo), "commit": subprocess.check_output(
            ["git", "-C", str(EXTERNAL / repo), "rev-parse", "HEAD"], text=True).strip()
        } for method, repo in REPOSITORIES.items()},
        "packages": dict(sorted(versions.items())),
        "added_packages": {name: versions[name] for name in SUPPLEMENTED_PACKAGES},
        "reinstalled_packages": {"packaging": packaging.__version__, "requests": requests.__version__},
        "patches_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted((OUT / "patches").glob("*.patch"))},
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            SPEC, Path(__file__), Path("published_methods_report.py"),
            Path("tests/test_published_methods_benchmark.py"), T22_PREDICTIONS
        )},
    }


def stage1(method, probe, seed, dataset, fold):
    import torch

    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    sys.path.insert(0, str(EXTERNAL / REPOSITORIES[method]))
    name = "probe_r1" if probe else "stage1r1"
    stem = f"{name}_{method}_{dataset}_s{seed}"
    if method in ("BrainOOD", "DeCI"):
        stem += f"_f{fold}"
    print(f"START T23 {stem}", flush=True)
    if dataset == "author":
        assert method == "BNT"
        rows, matrices = author_abide()
    else:
        rows = benchmark_rows("ABIDE-I")
        series = read_series("ABIDE-I", rows)
    log = OUT / f"{stem}_epochs.csv"
    if method == "BrainGNN":
        from imports.utils import train_val_test_split

        # The native data loader orders files by the final numeric subject ID.
        ordering = np.argsort(rows.subject_id.str.rsplit("_", n=1).str[-1].astype(int).to_numpy())
        split = tuple(ordering[part] for part in train_val_test_split())
        validate_split(rows, *split)
        graphs = braingnn_graphs(rows, series)
        np.testing.assert_array_equal([graph.y.item() for graph in graphs], rows.label)
        pred, outcome = train_braingnn(rows, graphs, split, log, probe, seed)
    elif method == "DeCI":
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(rows, rows.label)
        train, held = list(outer)[fold]
        # In the author CV evaluation, the held-out fold also selects the checkpoint.
        split = train, held, held
        pred, outcome = deci_training(rows, deci_input(series), split, seed, log, probe)
    elif method == "BrainOOD":
        train, valid, test, ood_valid = list(brainood_splits(rows, seed))[fold]
        split = train, valid, test
        validate_split(rows, *split)
        matrices = np.stack([pearson(ts) for ts in series])
        pred, outcome = brainood_training(rows, brainood_graphs(rows, matrices), split, seed, log,
                                          probe, ood_valid=ood_valid)
    else:
        if dataset == "local":
            matrices = np.stack([pearson(ts) for ts in series])
        np.random.seed(seed)
        batch_size = 64 if method == "BNT" else 16
        cfg = bnt_config(method, matrices.shape[1], int(len(rows) * .7))
        split = paper_bnt_split(rows, seed) if method == "BNT" else native_bnt_split(rows, cfg)
        pred, outcome = train_bnt(method, rows, matrices, split, seed, log, probe, batch_size=batch_size)
        outcome["batch_size"] = batch_size
    destination = OUT / f"{stem}.json"
    outcome["split_counts"] = [len(part) for part in split]
    if pred is not None:
        _, _, test = split
        outcome["auc"] = roc_auc_score(rows.label.iloc[test], pred)
        rows.iloc[test][["subject_id", "site", "label"]].assign(method=method, score=pred, seed=seed).to_csv(
            OUT / f"{stem}_predictions.csv", index=False
        )
        assignment = dict(phase="stage1r1", method=method, dataset=dataset, seed=seed, fold=fold)
        for role, part in zip(("train", "validation", "test"), split, strict=True):
            assignment[role] = rows.subject_id.iloc[part].tolist()
        with (OUT / "splits.jsonl").open("a") as manifest:
            manifest.write(json.dumps(assignment) + "\n")
    destination.write_text(json.dumps(outcome, indent=2) + "\n")
    print(f"TRAIN_DONE T23 {stem} seconds={outcome['seconds']:.3f}", flush=True)


def eligible_methods():
    return json.loads((OUT / "stage1_r2_complete.json").read_text())["eligible_methods"]


def stage2_worker(method, phase, worker, workers, barrier):
    import torch

    assert method in eligible_methods() and torch.cuda.is_available()
    torch.set_num_threads(1)
    sys.path.insert(0, str(EXTERNAL / REPOSITORIES[method]))
    measuring = phase != "stage2-worker"
    probe = THROUGHPUT_EPOCHS[method] if phase == "throughput-worker" else False
    prefix = f"wave_p{workers}" if probe else ("timing" if measuring else "loso")
    print(f"START T23 {prefix} method={method} worker={worker}", flush=True)
    for cohort in ("ABIDE-I",) if measuring else COHORTS:
        rows = benchmark_rows(cohort)
        series = read_series(cohort, rows)
        sites = tuple(sorted(rows.site.unique()))
        if measuring:
            sites = (min(sites, key=lambda site: int(rows.site.eq(site).sum())),)
        if method == "DeCI":
            np.testing.assert_array_equal(sorted(rows.loc[[len(ts) < 120 for ts in series], "site"].unique()),
                                          PADDED_SITES[cohort])
            values = deci_input(series)
        else:
            values = np.stack([pearson(ts) for ts in series])
            if method == "BrainOOD":
                values = brainood_graphs(rows, values)
        del series
        for fold, site in enumerate(sites):
            split = loso_split(rows, site)
            train, valid, test = split
            validate_split(rows, *split)
            assert set(rows.site.iloc[test]) == {site} and site not in set(rows.site.iloc[np.r_[train, valid]])
            seeds = (worker,) if measuring else [seed for seed in SEEDS
                                                if (fold * len(SEEDS) + seed) % workers == worker]
            for seed in seeds:
                stem = f"{prefix}_{method}_{cohort}_{site}_s{seed}"
                result_path = OUT / f"{stem}.json"
                if result_path.exists() and not probe:
                    continue
                log = OUT / f"{stem}_epochs.csv"
                torch.cuda.reset_peak_memory_stats()
                if barrier is not None:
                    (barrier / f"{worker}.ready").touch()
                    while not (barrier / "start").exists():
                        sleep(.02)
                started = perf_counter()
                if method == "BrainOOD":
                    pred, outcome = brainood_training(rows, values, split, seed, log, probe, site_validation=True)
                elif method == "DeCI":
                    pred, outcome = deci_training(rows, values, split, seed, log, probe, site_validation=True)
                else:
                    batch_size = 64 if method == "BNT" else 16
                    pred, outcome = train_bnt(method, rows, values, split, seed, log, probe, batch_size=batch_size,
                                              site_validation=True)
                ended = perf_counter()
                elapsed = ended - started
                if not probe:
                    assert np.isfinite(pred).all() and len(pred) == len(test)
                outcome.update(cohort=cohort, site=site, seed=seed, method=method, wall_seconds=elapsed,
                               started=started, ended=ended, n_train=len(train), n_valid=len(valid), n_test=len(test),
                               gpu=torch.cuda.get_device_name(), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                               peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
                assert outcome["peak_allocated_mib"] > 0
                if not measuring:
                    output = rows.iloc[test][["subject_id", "site", "label"]].assign(
                        cohort=cohort, method=method, seed=seed, score=pred, seconds=outcome["seconds"]
                    )
                    output.to_csv(OUT / f"{stem}_predictions.csv", index=False)
                    assignment = dict(phase="stage2", method=method, seed=seed, cohort=cohort, site=site)
                    for role, indices in zip(("train", "validation", "test"), split, strict=True):
                        assignment[role] = rows.subject_id.iloc[indices].tolist()
                    with (OUT / "splits.jsonl").open("a") as stream:
                        fcntl.flock(stream, fcntl.LOCK_EX)
                        stream.write(json.dumps(assignment) + "\n")
                temporary = result_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(outcome, indent=2) + "\n")
                temporary.replace(result_path)
                torch.cuda.empty_cache()
                print(f"TRAIN_DONE T23 {stem} seconds={elapsed:.3f}", flush=True)


def worker_command(phase, method, worker, workers):
    return [sys.executable, str(Path(__file__)), phase, "--method", method,
            "--worker", str(worker), "--workers", str(workers)]


def stop_workers(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        process.wait()


def gpu_memory():
    used, total = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return int(used), int(total)


def throughput_wave(method, workers):
    logs = [OUT / f"wave_{method}_p{workers}_w{worker}.log" for worker in range(workers)]
    baseline, capacity = gpu_memory()
    peak, samples = baseline, 0
    processes = []
    with TemporaryDirectory(prefix="t23-wave-") as directory:
        barrier = Path(directory)
        try:
            for worker, path in enumerate(logs):
                command = worker_command("throughput-worker", method, worker, workers)
                with path.open("w") as stream:
                    processes.append(subprocess.Popen(command + ["--barrier", directory], stdout=stream,
                                                      stderr=subprocess.STDOUT))
            released = False
            while True:
                statuses = [process.poll() for process in processes]
                failed = [worker for worker, status in enumerate(statuses) if status not in (None, 0)]
                if failed or all(status == 0 for status in statuses):
                    break
                if not released and len(list(barrier.glob("*.ready"))) == workers:
                    (barrier / "start").touch()
                    released = True
                if released:
                    used, _ = gpu_memory()
                    peak = max(peak, used)
                    samples += 1
                sleep(.25)
        finally:
            stop_workers(processes)
    record = dict(workers=workers, device_baseline_mib=baseline, device_peak_mib=peak,
                  device_capacity_mib=capacity, device_samples=samples)
    if failed:
        messages = [logs[worker].read_text() for worker in failed]
        if any("CUDA out of memory" in message for message in messages):
            return record | dict(status="显存不足", logs=[str(logs[worker]) for worker in failed])
        raise RuntimeError(f"{method} throughput failure, see {logs[failed[0]]}")
    runs = [json.loads(path.read_text()) for path in sorted(OUT.glob(f"wave_p{workers}_{method}_*.json"))]
    assert len(runs) == workers and {r["seed"] for r in runs} == set(range(workers)) and samples > 0
    assert all(r["measured_epochs"] == THROUGHPUT_EPOCHS[method] for r in runs)
    wall = max(r["ended"] for r in runs) - min(r["started"] for r in runs)
    return record | dict(status="完成", wall_seconds=wall, epochs=sum(r["measured_epochs"] for r in runs),
                         epochs_per_second=sum(r["measured_epochs"] for r in runs) / wall,
                         peak_process_reserved_mib=max(r["peak_reserved_mib"] for r in runs))


def timing_campaign():
    methods = eligible_methods()
    print("START T23 single GPU timing", flush=True)
    for method in methods:
        subprocess.run(worker_command("timing-worker", method, 0, 1), check=True)
        waves = []
        for workers in (1, 2, 3):
            wave = throughput_wave(method, workers)
            waves.append(wave)
            print(f"THROUGHPUT_DONE T23 {method} processes={workers} status={wave['status']} "
                  f"peak={wave['device_peak_mib']} MiB", flush=True)
        (OUT / f"throughput_{method}.json").write_text(json.dumps(waves, indent=2) + "\n")
    subprocess.run([sys.executable, "published_methods_report.py"], check=True)
    print("COMPLETE T23 stage 2 timing", flush=True)


def stage2_campaign():
    timing = json.loads((OUT / "timing.json").read_text())
    methods = eligible_methods()
    assert methods == list(STAGE2_ORDER)
    assert timing["estimated_seconds"] <= timing["budget_seconds"] == STAGE2_BUDGET_SECONDS
    assert timing["selected_workers"] == STAGE2_WORKERS
    started = perf_counter()
    deadline = started + STAGE2_BUDGET_SECONDS
    method_seconds = {}
    print(f"START T23 stage 2 fits={timing['n_trainings']}", flush=True)
    for method in methods:
        method_started = perf_counter()
        workers = timing["selected_workers"][method]
        processes = []
        try:
            for worker in range(workers):
                processes.append(subprocess.Popen(worker_command("stage2-worker", method, worker, workers)))
            while True:
                statuses = [process.poll() for process in processes]
                if any(code not in (None, 0) for code in statuses):
                    raise RuntimeError(f"T23 stage 2 worker failed for {method}: {statuses}")
                if all(code == 0 for code in statuses):
                    break
                if perf_counter() >= deadline:
                    raise TimeoutError(f"T23 stage 2 reached its 16-hour wall limit during {method}")
                sleep(.4)
        finally:
            stop_workers(processes)
        subprocess.run([sys.executable, "published_methods_report.py", "--publish-method", method], check=True)
        method_seconds[method] = perf_counter() - method_started
        print(f"METHOD_DONE T23 {method} predictions=outputs/T23/predictions_{method}.csv", flush=True)
    (OUT / "run_wall.json").write_text(json.dumps(dict(total_seconds=perf_counter() - started,
                                                      method_seconds=method_seconds), indent=2) + "\n")
    subprocess.run([sys.executable, "published_methods_report.py"], check=True)
    print(f"COMPLETE T23 stage 2 fits={timing['n_trainings']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("config", "probe", "stage1", "timing", "stage2",
                                          "timing-worker", "throughput-worker", "stage2-worker"))
    parser.add_argument("--method", choices=AVAILABLE_STAGE1)
    parser.add_argument("--seed", type=int, choices=STAGE1_SEEDS, default=0)
    parser.add_argument("--dataset", choices=("local", "author"), default="local")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--barrier", type=Path)
    args = parser.parse_args()
    if args.phase == "config":
        OUT.mkdir(exist_ok=True)
        (OUT / "patches").mkdir(exist_ok=True)
        (OUT / "config.json").write_text(json.dumps(config(), indent=2) + "\n")
    elif args.phase == "timing":
        timing_campaign()
    elif args.phase == "stage2":
        stage2_campaign()
    elif args.phase.endswith("-worker"):
        stage2_worker(args.method, args.phase, args.worker, args.workers, args.barrier)
    else:
        stage1(args.method, args.phase == "probe", args.seed, args.dataset, args.fold)


if __name__ == "__main__":
    main()
