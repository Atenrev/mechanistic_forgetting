import os
import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure src is importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from datasets.feature_dataset import (
    create_classes_from_dict,
    FeatureDataset,
    generate_random_classes,
)


@pytest.fixture(autouse=True)
def set_seeds():
    np.random.seed(42)
    import random as pyrandom
    import torch

    pyrandom.seed(42)
    torch.manual_seed(42)
    yield


def _find_col_index(dataset: FeatureDataset, feature_name: str) -> int:
    return dataset.features.index(feature_name)


def test_uniform_feature_activation_and_mean():
    class_defs = [
        {
            "className": "C0",
            "features": [
                {
                    "featureName": "U1",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.3,
                    "importance": 0.9,
                }
            ],
        }
    ]

    classes = create_classes_from_dict(class_defs)
    n = 10000
    ds = FeatureDataset(classes, n_samples=n, normalize=False)

    col = _find_col_index(ds, "U1")
    vals = np.asarray(ds.data)[:, col]

    active = vals > 0
    active_rate = active.mean()
    # Expected active rate ~ 1 - sparsity
    assert abs(active_rate - (1 - 0.3)) < 0.03

    # Among active samples, values should follow Uniform(0,1) -> mean ~ 0.5
    if active.sum() > 0:
        mean_active = vals[active].mean()
        assert abs(mean_active - 0.5) < 0.03


def test_gaussian_feature_stats():
    # Use mean high enough to avoid truncation issues
    class_defs = [
        {
            "className": "C0",
            "features": [
                {
                    "featureName": "G1",
                    "distribution": {"name": "gaussian", "mean": 3.0, "std": 0.5},
                    "sparsity": 0.1,
                    "importance": 0.5,
                }
            ],
        }
    ]

    classes = create_classes_from_dict(class_defs)
    n = 20000
    ds = FeatureDataset(classes, n_samples=n, normalize=False)

    col = _find_col_index(ds, "G1")
    vals = np.asarray(ds.data)[:, col]

    active = vals > 0
    active_rate = active.mean()
    assert abs(active_rate - (1 - 0.1)) < 0.03

    if active.sum() > 0:
        mean_active = vals[active].mean()
        std_active = vals[active].std()
        assert abs(mean_active - 3.0) < 0.07
        assert abs(std_active - 0.5) < 0.07


def test_correlated_features_activate_together():
    # Two uniform features, B correlated to A; same sparsity so group rate is unambiguous
    class_defs = [
        {
            "className": "C0",
            "features": [
                {
                    "featureName": "A",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.4,
                    "importance": 1.0,
                },
                {
                    "featureName": "B",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.4,
                    "importance": 1.0,
                    "correlated_to": "A",
                },
            ],
        }
    ]

    classes = create_classes_from_dict(class_defs)
    n = 10000
    ds = FeatureDataset(classes, n_samples=n, normalize=False)

    col_a = _find_col_index(ds, "A")
    col_b = _find_col_index(ds, "B")

    va = np.asarray(ds.data)[:, col_a]
    vb = np.asarray(ds.data)[:, col_b]

    act_a = va > 0
    act_b = vb > 0

    # They should almost always match
    mismatch_rate = (act_a ^ act_b).mean()
    assert mismatch_rate < 0.01

    # Group activation rate ~ 1 - sparsity
    assert abs(act_a.mean() - 0.6) < 0.03
    assert abs(act_b.mean() - 0.6) < 0.03


def test_importances_and_sparsities_recorded():
    # Two classes with disjoint features so we can check non-class features are zero/importance 0
    class_defs = [
        {
            "className": "C0",
            "features": [
                {
                    "featureName": "A",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.2,
                    "importance": 0.7,
                }
            ],
        },
        {
            "className": "C1",
            "features": [
                {
                    "featureName": "C",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.2,
                    "importance": 0.8,
                }
            ],
        },
    ]
    classes = create_classes_from_dict(class_defs)
    n = 2000
    ds = FeatureDataset(classes, n_samples=n, normalize=False)

    col_a = _find_col_index(ds, "A")
    col_c = _find_col_index(ds, "C")

    # Find an index generated from class 0
    idx0 = next(i for i, t in enumerate(ds.targets) if t == 0)

    imp_vec = np.asarray(ds.importances)[idx0]
    spars_vec = np.asarray(ds.sparsities)[idx0]

    assert abs(imp_vec[col_a] - 0.7) < 1e-6
    assert abs(spars_vec[col_a] - 0.2) < 1e-6

    # Non-class feature C should have importance 0 and sparsity 1
    assert abs(imp_vec[col_c] - 0.0) < 1e-6
    assert abs(spars_vec[col_c] - 1.0) < 1e-6


def test_normalization_range_and_nans():
    class_defs = [
        {
            "className": "C0",
            "features": [
                {
                    "featureName": "U1",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.5,
                    "importance": 1.0,
                },
                {
                    "featureName": "U2",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.5,
                    "importance": 1.0,
                },
            ],
        }
    ]
    classes = create_classes_from_dict(class_defs)
    ds = FeatureDataset(classes, n_samples=100, normalize=True)

    x, y, imp = ds[0]

    x_np = x.numpy()
    assert np.isfinite(x_np).all()
    assert x_np.min() >= 0.0 - 1e-6
    assert x_np.max() <= 1.0 + 1e-6


def test_regression_task_targets_from_raw_features():
    # One class, regression target: sum of features
    class_defs = [
        {
            "className": "C0",
            "features": [
                {
                    "featureName": "U1",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.0,
                    "importance": 1.0,
                },
                {
                    "featureName": "U2",
                    "distribution": {"name": "uniform", "min": 0.0, "max": 1.0},
                    "sparsity": 0.0,
                    "importance": 1.0,
                },
            ],
        }
    ]

    # Simple regression: sum across features
    def sum_fn(arr):
        return arr.sum(axis=1).tolist()

    classes = create_classes_from_dict(class_defs)

    class DummyTask:
        def __init__(self, fn, n_tasks=1):
            self.fn = fn
            self.n_tasks = n_tasks
        def __call__(self, features, current_class):
            return self.fn(features)

    task = DummyTask(sum_fn, n_tasks=1)
    ds = FeatureDataset(classes, n_samples=200, normalize=False, task_transformation=task)

    # Check a handful of samples
    for i in range(0, len(ds), max(1, len(ds)//10)):
        x, y, imp = ds[i]
        # y should equal sum of raw, unnormalized features at i
        expected = float(np.asarray(ds.data)[i].sum())
        assert abs(float(y.item()) - expected) < 1e-6


def test_per_class_importance_and_sparsity_matrices():
    # Three classes with overlapping and disjoint features; S appears in C0 and C1 with different params
    class_defs = [
        {
            "className": "C0",
            "features": [
                {"featureName": "A", "distribution": {"name": "uniform", "min": 0.0, "max": 1.0}, "sparsity": 0.2, "importance": 0.9},
                {"featureName": "S", "distribution": {"name": "uniform", "min": 0.0, "max": 1.0}, "sparsity": 0.3, "importance": 0.6},
            ],
        },
        {
            "className": "C1",
            "features": [
                {"featureName": "B", "distribution": {"name": "uniform", "min": 0.0, "max": 1.0}, "sparsity": 0.4, "importance": 0.8},
                {"featureName": "S", "distribution": {"name": "uniform", "min": 0.0, "max": 1.0}, "sparsity": 0.1, "importance": 0.2},
            ],
        },
        {
            "className": "C2",
            "features": [
                {"featureName": "D", "distribution": {"name": "uniform", "min": 0.0, "max": 1.0}, "sparsity": 0.5, "importance": 0.7},
            ],
        },
    ]

    classes = create_classes_from_dict(class_defs)
    ds = FeatureDataset(classes, n_samples=900, normalize=False)

    all_feats = ["A", "B", "S", "D"]
    cols = {f: ds.features.index(f) for f in all_feats if f in ds.features}

    expected = {
        0: {"A": (0.2, 0.9), "S": (0.3, 0.6)},
        1: {"B": (0.4, 0.8), "S": (0.1, 0.2)},
        2: {"D": (0.5, 0.7)},
    }

    imp_arr = np.asarray(ds.importances)
    sp_arr = np.asarray(ds.sparsities)

    for class_idx in range(3):
        idxs = [i for i, t in enumerate(ds.targets) if t == class_idx][:10]
        assert idxs, f"No samples found for class {class_idx}"
        for i in idxs:
            for feat in all_feats:
                if feat not in cols:
                    continue
                c = cols[feat]
                if feat in expected[class_idx]:
                    exp_s, exp_i = expected[class_idx][feat]
                    assert abs(imp_arr[i, c] - exp_i) < 1e-6
                    assert abs(sp_arr[i, c] - exp_s) < 1e-6
                else:
                    # Absent features must be importance 0 and sparsity 1
                    assert abs(imp_arr[i, c] - 0.0) < 1e-6
                    assert abs(sp_arr[i, c] - 1.0) < 1e-6


def test_generate_random_classes_overlap():
    n_classes = 2
    n_features = 100
    n_tasks = 2
    n_features_per_class = n_features // n_classes
    settings = [
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.5),
        (1.0, 1.0),
        (0.0, 0.0),
    ]
    for activation_overlap, importance_overlap in settings:
        classes, _ = generate_random_classes(
            distribution="uniform",
            sparsity=0.0,
            n_classes=n_classes,
            n_features=n_features,
            n_tasks=n_tasks,
            permute_importances=False,
            equal_importances=True,
            activation_overlap=activation_overlap,
            importance_overlap=importance_overlap
        )
        
        for c in classes:
            num_important = sum(1 for f in c.features if f.importance > 0)
            num_active = sum(1 for f in c.features if f.sparsity < 1.0)
            assert abs(num_important - n_features_per_class - int(n_features_per_class*importance_overlap)) < 1e-6, (
                f"Class {c.name} has {num_important}/{n_features} important features, "
                f"expected {n_features_per_class} + {int(n_features_per_class*importance_overlap)} "
                f"with activation_overlap={activation_overlap} and importance_overlap={importance_overlap}"
            )
            assert abs(num_active - n_features_per_class - int(n_features_per_class*activation_overlap)) < 1e-6, (
                f"Class {c.name} has {num_active}/{n_features} active features, "
                f"expected {n_features_per_class} + {int(n_features_per_class*activation_overlap)} "
                f"with activation_overlap={activation_overlap} and importance_overlap={importance_overlap}"
            )


def test_empirical_overlap_matches_definition():
    """ Create a dataset with known overlap settings and verify empirical overlap matches on the data. """
    n_classes = 3
    n_features = 90
    n_tasks = n_classes
    n_features_per_class = n_features // n_classes
    settings = [
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.5),
        (1.0, 1.0),
        (0.0, 0.0),
    ]
    n_samples = 1000
    sparsity = 0.0

    for activation_overlap, importance_overlap in settings:
        classes, feature_info = generate_random_classes(
            distribution="uniform",
            sparsity=sparsity,
            n_classes=n_classes,
            n_features=n_features,
            n_tasks=n_tasks,
            permute_importances=False,
            equal_importances=True,
            activation_overlap=activation_overlap,
            importance_overlap=importance_overlap
        )

        ds = FeatureDataset(classes, n_samples=n_samples, normalize=False)

        # Check that all samples from the same task have the same set of important and active features
        task_to_imp_features = {}
        task_to_active_features = {}
        
        for task_id in range(n_tasks):
            task_to_imp_features[task_id] = set()
            task_to_active_features[task_id] = set()
            
        for i, t in enumerate(ds.targets):
            t = int(t)
            imp_vec = np.asarray(ds.importances)[i]
            spars_vec = np.asarray(ds.sparsities)[i]
            
            for j, feat_name in enumerate(ds.features):
                if imp_vec[j] > 0:
                    task_to_imp_features[t].add(feat_name)
                if spars_vec[j] < 1.0:
                    task_to_active_features[t].add(feat_name)
                    
        for task_id in range(n_tasks):
            imp_feats = task_to_imp_features[task_id]
            active_feats = task_to_active_features[task_id]
            # Expected number of important and active features
            expected_n_imp = n_features_per_class + int(n_features_per_class * importance_overlap) * (n_classes - 1)
            expected_n_active = n_features_per_class + int(n_features_per_class * activation_overlap) * (n_classes - 1)
            assert abs(len(imp_feats) - expected_n_imp) < 3, (
                f"Task {task_id} has {len(imp_feats)}/{n_features} important features, "
                f"expected {expected_n_imp} with activation_overlap={activation_overlap} and importance_overlap={importance_overlap}"
            )
            assert abs(len(active_feats) - expected_n_active) < 3, (
                f"Task {task_id} has {len(active_feats)}/{n_features} active features, "
                f"expected {expected_n_active} with activation_overlap={activation_overlap} and importance_overlap={importance_overlap}"
            )