import numpy as np
import torch
import random
import logging
import concurrent.futures

from tqdm import tqdm
from typing import List, Any, Callable, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
from torch.utils.data import Dataset


@dataclass
class BaseClass:
    name: str
    features: List["BaseFeature"]

    def __str__(self):
        return self.__class__.__name__


class BaseFeature(ABC):

    def __init__(
        self,
        name: str,
        sparsity: float = 0.0,
        importance: float = 1.0,
        correlated_to: Optional["BaseFeature"] = None,
        correlated_features: Optional[List["BaseFeature"]] = None,
        *args,
        **kwargs
    ):
        self.name = name
        self.sparsity = sparsity
        self.importance = importance
        self.correlated_to = correlated_to
        self.correlated_features = correlated_features

        assert 0 <= self.sparsity <= 1, "Sparsity must be between 0 and 1"
        assert self.correlated_to is None and self.correlated_features \
            or self.correlated_to is not None and not self.correlated_features \
            or self.correlated_to is None and not self.correlated_features, \
            "correlated_to and correlated_features must be mutually exclusive"

        self.activation_buffer = []

        if self.correlated_to is not None:
            if self.correlated_to.correlated_to is None:
                if self.correlated_to.correlated_features is None:
                    self.correlated_to.correlated_features = [self]
                else:
                    self.correlated_to.correlated_features.append(self)
        elif self.correlated_features is not None:
            for f in self.correlated_features:
                f.correlated_to = self

    def set_activation_buffer(self, is_active: bool, exclude: "BaseFeature"):
        assert self.correlated_features, "No correlated features to set activation buffer"

        if len(self.activation_buffer) == 0:
            for f in self.correlated_features:
                if f is not exclude:
                    f.is_active = is_active
                    self.activation_buffer.append(f)

            if self is not exclude:
                self.is_active = is_active
                self.activation_buffer.append(self)

    @abstractmethod
    def generation_fn(self) -> float:
        pass

    def generate(self):
        first_to_trigger = True

        if self.correlated_to is not None:
            if self in self.correlated_to.activation_buffer:
                self.correlated_to.activation_buffer.remove(self)
                first_to_trigger = False

        elif self.correlated_features:
            if self in self.activation_buffer:
                self.activation_buffer.remove(self)
                first_to_trigger = False

        if first_to_trigger:
            self.is_active = np.random.uniform() > self.sparsity

            if self.correlated_features:
                self.set_activation_buffer(self.is_active, exclude=self)
            elif self.correlated_to:
                self.correlated_to.set_activation_buffer(
                    self.is_active, exclude=self)

        if self.is_active:
            return self.generation_fn()
        else:
            return 0.0

    def __str__(self):
        return f"{self.__class__.__name__}(name={self.name})"


class UniformFeature(BaseFeature):
    def __init__(
        self,
        name: str,
        min: float = 0.0,
        max: float = 1.0,
        sparsity: float = 0,
        importance: float = 1.0,
        correlated_to: Optional[BaseFeature] = None,
        correlated_features: Optional[List[BaseFeature]] = None,
        *args,
        **kwargs
    ):
        super().__init__(name, sparsity, importance,
                         correlated_to, correlated_features, *args, **kwargs)
        self.min = min
        self.max = max

    def generation_fn(self):
        return np.random.uniform(self.min, self.max)

    def __str__(self):
        return f"{self.__class__.__name__}(min={self.min}, max={self.max})"


class GaussianFeature(BaseFeature):
    def __init__(
        self,
        name: str,
        mean: float = 0.0,
        std: float = 1.0,
        sparsity: float = 0,
        importance: float = 1.0,
        correlated_to: Optional[BaseFeature] = None,
        correlated_features: Optional[List[BaseFeature]] = None,
        *args,
        **kwargs
    ):
        super().__init__(name, sparsity, importance,
                         correlated_to, correlated_features, *args, **kwargs)
        self.mean = mean
        self.std = std

    def generation_fn(self):
        return np.random.normal(self.mean, self.std)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std})"


class ReconstructionTask:
    def __call__(self, features: np.ndarray, current_class) -> np.ndarray:
        return features


class RegressionTask:
    def __init__(self, target_function: List[Callable], n_tasks: int):
        self.target_functions = target_function
        self.n_tasks = n_tasks

    def __call__(self, features: np.ndarray, current_class) -> np.ndarray:
        return self.target_functions[current_class // self.n_tasks](features)


class FeatureDataset(Dataset):
    def __init__(self, classes: List[BaseClass], n_samples: int, normalize: bool = False, task_transformation: Any = None):
        self.classes = classes
        self.class_names = [c.name for c in classes]
        self.features = self.get_unique_features()
        self.normalize = normalize
        self.task_transformation = task_transformation

        # Initialize dataset variables
        self.data = torch.tensor([])
        self.targets = torch.tensor([])
        self.importances = torch.tensor([])
        self.sparsities = torch.tensor([])
        self.generate_dataset(n_samples)

    def get_unique_features(self) -> List[str]:
        features = []
        for c in self.classes:
            features += [f.name for f in c.features]

        features = list(set(features))
        features.sort()

        return features

    def _generate_class_samples(self, args):
        # Vectorized feature generation across samples and correlation groups
        class_idx, obj, num_samples = args
        feature_names = [f.name for f in obj.features]
        feature_map = {f.name: f for f in obj.features}
        feature_obj_to_col = {feature_map[name]: self.features.index(
            name) for name in feature_names}

        n_total_feats = len(self.features)
        class_feature_matrix = np.zeros(
            (num_samples, n_total_feats), dtype=float)
        # If a feature is not in the class, it will have a sparity of 1 (always inactive)
        class_sparsity_matrix = np.ones(
            (num_samples, n_total_feats), dtype=float)
        # If a feature is not in the class, it will have 0 importance
        class_importance_matrix = np.zeros(
            (num_samples, n_total_feats), dtype=float)

        # Build correlation graph limited to this class' features
        feats = list(feature_obj_to_col.keys())
        adj = {f: set() for f in feats}
        for f in feats:
            if getattr(f, "correlated_to", None) is not None and f.correlated_to in adj:
                adj[f].add(f.correlated_to)
                adj[f.correlated_to].add(f)
            if getattr(f, "correlated_features", None):
                for g in f.correlated_features:
                    if g in adj:
                        adj[f].add(g)
                        adj[g].add(f)

        # Connected components = correlation groups
        visited = set()
        components = []
        for f in feats:
            if f in visited:
                continue
            stack = [f]
            comp = set()
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.add(cur)
                stack.extend(adj[cur] - visited)
            components.append(comp)

        # Choose a leader per group using local feature order to match original semantics
        order_map = {feature_map[name]: i for i,
                     name in enumerate(feature_names)}
        actives = {}
        for comp in components:
            leader = min(comp, key=lambda x: order_map.get(x, 1e9))
            active_mask = (np.random.rand(num_samples) > leader.sparsity)
            for f in comp:
                actives[f] = active_mask

        # Generate values vectorized per feature and apply activation masks
        for f, col_idx in feature_obj_to_col.items():
            if isinstance(f, UniformFeature):
                vals = np.random.uniform(f.min, f.max, size=num_samples)
            elif isinstance(f, GaussianFeature):
                vals = np.random.normal(f.mean, f.std, size=num_samples)
            else:
                # Fallback to scalar generation if custom feature type
                vals = np.array([f.generation_fn()
                                for _ in range(num_samples)], dtype=float)

            mask = actives.get(f)
            if mask is None:
                # Should not happen, but default to independent activation
                mask = (np.random.rand(num_samples) > f.sparsity)
            vals = np.where(mask, vals, 0.0)
            vals = np.maximum(0.0, vals)

            class_feature_matrix[:, col_idx] = vals
            class_importance_matrix[:, col_idx] = f.importance
            class_sparsity_matrix[:, col_idx] = f.sparsity

        return {
            'data': class_feature_matrix,
            'targets': [class_idx] * num_samples,
            'importances': class_importance_matrix,
            'sparsities': class_sparsity_matrix,
            'class_idx': class_idx,
            'num_samples': num_samples
        }

    def generate_dataset(self, n_samples: int):
        logging.info(f"Generating dataset with {n_samples} samples per class.")
        logging.info(f"Unique features: {len(self.features)}")
        logging.info(f"Unique classes: {len(self.classes)}")

        self.data = []
        self.targets = []
        self.true_targets = []
        self.importances = []
        self.sparsities = []

        samples_per_class = n_samples // len(self.classes)
        residue = n_samples % len(self.classes)

        args_list = []
        for class_idx, obj in enumerate(self.classes):
            num_samples = samples_per_class + (1 if class_idx < residue else 0)
            args_list.append((class_idx, obj, num_samples))

        results = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            for result in tqdm(executor.map(self._generate_class_samples, args_list), total=len(args_list), desc="Generating samples"):
                results.append(result)

        for result in results:
            self.data.extend(result['data'])
            self.targets.extend(result['targets'])
            if self.task_transformation:
                self.true_targets.extend(self.task_transformation(
                    result['data'], result['class_idx']))
            else:
                self.true_targets.extend(
                    [result['class_idx']] * result['num_samples'])
            self.importances.extend(result['importances'])
            self.sparsities.extend(result['sparsities'])

        self.data = torch.tensor(self.data, dtype=torch.float32)
        self.targets = torch.tensor(self.targets, dtype=torch.long)
        self.true_targets = torch.tensor(
            self.true_targets, dtype=torch.float32)
        self.importances = torch.tensor(self.importances, dtype=torch.float32)
        self.sparsities = torch.tensor(self.sparsities, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        feature_vector = self.data[idx]
        targets = self.true_targets[idx]
        importance_vector = self.importances[idx]

        if self.normalize:
            feature_vector = (feature_vector - torch.min(feature_vector)) / \
                             (torch.max(feature_vector) - torch.min(feature_vector))
            feature_vector = torch.nan_to_num(feature_vector)

        return feature_vector, \
            targets, \
            importance_vector


def create_classes_from_dict(class_definitions: List[dict]) -> List[BaseClass]:
    """
    Create instances of BaseClass with specified features.

    Args:
        class_definitions (List[dict]): List of dictionaries containing class and feature specifications.

    Returns:
        List[BaseClass]: List of BaseClass instances.
    """
    created_classes = []

    for class_def in class_definitions:
        feature_map = {}  # To resolve correlated_to references
        class_name = class_def["className"]
        features = class_def["features"]

        # Prepare feature instances
        feature_instances = []
        for feature in features:
            feature_name = feature["featureName"]
            distribution = feature["distribution"]
            distribution_name = distribution["name"]
            sparsity = feature.get("sparsity", 1.0)
            # Default to 0.0 if not specified
            importance = feature.get("importance", 0.0)
            correlated_to_name = feature.get("correlated_to", None)

            # Create the feature instance based on the distribution type
            if distribution_name == "uniform":
                min_val = distribution.get("min", 0.0)
                max_val = distribution.get("max", 1.0)
                feature_instance = UniformFeature(
                    name=feature_name,
                    min=min_val,
                    max=max_val,
                    sparsity=sparsity,
                    importance=importance
                )
            elif distribution_name == "gaussian":
                mean = distribution.get("mean", 0.0)
                std = distribution.get("std", 1.0)
                feature_instance = GaussianFeature(
                    name=feature_name,
                    mean=mean,
                    std=std,
                    sparsity=sparsity,
                    importance=importance
                )
            else:
                raise ValueError(
                    f"Unsupported distribution type: {distribution_name}")

            feature_instances.append(feature_instance)
            feature_map[feature_name] = feature_instance

        # Resolve correlations
        for feature in features:
            feature_name = feature["featureName"]
            correlated_to_name = feature.get("correlated_to", None)
            if correlated_to_name:
                correlated_to_instance = feature_map.get(correlated_to_name)
                if not correlated_to_instance:
                    raise ValueError(
                        f"Correlated feature '{correlated_to_name}' not found.")
                feature_map[feature_name].correlated_to = correlated_to_instance
                if correlated_to_instance.correlated_features is None:
                    correlated_to_instance.correlated_features = [
                        feature_map[feature_name]]
                else:
                    correlated_to_instance.correlated_features.append(
                        feature_map[feature_name])

        # Create an instance of BaseClass
        created_class = BaseClass(name=class_name, features=feature_instances)
        created_classes.append(created_class)

    return created_classes


def generate_random_classes(
    distribution: str,
    sparsity: float,
    n_classes: int,
    n_features: int,
    n_tasks: int,
    permute_importances: bool = True,
    equal_importances: bool = False,
    activation_overlap: float = 0.0,
    importance_overlap: float = 0.0,
) -> Tuple[List[BaseClass], List[dict]]:
    """
    Generate random classes with specified features and distributions.

    Args:
        distribution (str): Distribution type for features (e.g., "uniform", "gaussian").
        sparsity (float): Sparsity level for features.
        n_classes (int): Total number of classes to generate.
        n_features (int): Total number of features to generate.
        n_tasks (int): Number of tasks to distribute classes across.
        permute_importances (bool): Whether to permute feature importances across tasks.
        equal_importances (bool): Whether to assign equal importance to all features.
        activation_overlap (float): Ratio of features with overlapping activation across tasks (0.0 to 1.0).
        importance_overlap (float): Ratio of features with overlapping importance across tasks (0.0 to 1.0).

    Returns:
        Tuple[List[BaseClass], List[dict]]: A tuple containing a list of BaseClass instances and their definitions.
    """
    assert n_classes % n_tasks == 0, "n_classes must be divisible by n_tasks"
    classes_per_task = n_classes // n_tasks

    # Generate global feature name pool
    all_feature_names = [f"F{j}" for j in range(n_features)]

    # Select activation-overlap and importance-overlap features independently
    n_activation_shared = int(round(n_features * activation_overlap))
    n_importance_shared = int(round(n_features * importance_overlap))
    all_indices = list(range(n_features))
    activation_indices = set(random.sample(all_indices, n_activation_shared))
    importance_indices = set(random.sample(all_indices, n_importance_shared))
    activation_shared_features = [all_feature_names[i]
                                  for i in activation_indices]
    importance_shared_features = [all_feature_names[i]
                                  for i in importance_indices]

    # Handle each type of unique features separately
    activation_unique_features = []
    importance_unique_features = []
    remaining_activation = list(
        set(all_feature_names) - set(activation_shared_features))
    remaining_importance = list(
        set(all_feature_names) - set(importance_shared_features))
    random.shuffle(remaining_activation)
    random.shuffle(remaining_importance)
    n_activation_unique_per_task = (n_features - n_activation_shared) // n_tasks
    n_importance_unique_per_task = (n_features - n_importance_shared) // n_tasks
    
    for task_id in range(n_tasks):
        start_a = task_id * n_activation_unique_per_task
        end_a = start_a + n_activation_unique_per_task
        activation_unique_features.append(
            remaining_activation[start_a:end_a])

        start_i = task_id * n_importance_unique_per_task
        end_i = start_i + n_importance_unique_per_task
        importance_unique_features.append(
            remaining_importance[start_i:end_i])

    if equal_importances:
        base_importances = [1.0] * n_features
    else:
        base_importances = [0.99 ** i for i in range(n_features)]

    class_definitions = []

    for task_id in range(n_tasks):
        # For each class in the task
        if task_id > 0 and permute_importances:
            random.shuffle(base_importances)

        # Features for this task: activation-shared + importance-shared + unique
        task_features = list(set(
            activation_shared_features
            + importance_shared_features
            + activation_unique_features[task_id]
            + importance_unique_features[task_id]
        ))

        # Indices for importances
        task_feature_indices = [
            all_feature_names.index(f) for f in task_features]
        random.shuffle(task_feature_indices)
        features_per_class = len(task_features) // classes_per_task

        assert len(
            task_features) % classes_per_task == 0, "Features per task must be divisible by classes_per_task"

        for local_class_id in range(classes_per_task):
            global_class_id = task_id * classes_per_task + local_class_id
            class_name = f"Class_{global_class_id}"
            class_feature_indices = task_feature_indices[
                local_class_id * features_per_class:(local_class_id + 1) * features_per_class]
            feature_names = [all_feature_names[i]
                             for i in class_feature_indices]
            class_importances = [base_importances[i]
                                 for i in class_feature_indices]

            features = []
            for feat_name, importance in zip(feature_names, class_importances):
                # Determine if this feature is activation-shared or importance-shared
                is_activation_shared = feat_name in activation_shared_features
                is_importance_shared = feat_name in importance_shared_features
                # For activation overlap, set sparsity to the provided value; for non-overlap, set to 1.0
                feature_sparsity = sparsity if is_activation_shared or feat_name in activation_unique_features[
                    task_id] else 1.0
                # For importance overlap, set importance to the base value; for non-overlap, set to 0.0
                feature_importance = importance if is_importance_shared or feat_name in importance_unique_features[
                    task_id] else 0.0
                feature_def = {
                    "featureName": feat_name,
                    "distribution": {
                        "name": distribution,
                        "min": 0.0,
                        "max": 1.0
                    },
                    "sparsity": feature_sparsity,
                    "importance": feature_importance
                }
                features.append(feature_def)

            # Add the rest of the features that are not part of this task with 0 importance and sparsity 1.0
            non_task_feats = list(set(all_feature_names) - set(feature_names))

            for feat_name in non_task_feats:
                feature_def = {
                    "featureName": feat_name,
                    "distribution": {
                        "name": distribution,
                        "min": 0.0,
                        "max": 1.0
                    },
                    "sparsity": 1.0,
                    "importance": 0.0
                }
                features.append(feature_def)

            class_definitions.append({
                "className": class_name,
                "features": features
            })

    classes = create_classes_from_dict(class_definitions)
    return classes, class_definitions


if __name__ == '__main__':
    import sys
    from pathlib import Path
    # This script should be run from the root of the project
    sys.path.append(str(Path(__file__).parent.parent))

    # import json
    # import os

    # with open(os.path.join(os.path.dirname(__file__), 'datasets', 'disjoint4feats.json'), 'r') as f:
    #     data = json.load(f)

    classes, class_defintions = generate_random_classes("uniform", 0.5, 2, 10, 2,
                                                        permute_importances=False,
                                                        equal_importances=True,
                                                        activation_overlap=0.2,
                                                        importance_overlap=0.2)

    for cla in classes:
        print("Class:", cla.name)
        for feat in cla.features:
            print("Name:", feat.name, "Sparsity:", feat.sparsity, "Importance:",
                  feat.importance, "Correlated to:", feat.correlated_to)

    dataset = FeatureDataset(classes, n_samples=10, normalize=True)

    for x, y, imp in dataset:
        if y == 1:
            print(x[:2], imp[:2])

    print(len(dataset))
    print(dataset[0])


__all__ = [
    "BaseClass",
    "BaseFeature",
    "UniformFeature",
    "GaussianFeature",
    'FeatureDataset',
    "ReconstructionTask",
    "RegressionTask",
    "create_classes_from_dict",
    "generate_random_classes",
    "generate_random_classes",
]
