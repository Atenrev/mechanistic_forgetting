import os
import json

from avalanche.benchmarks.utils.classification_dataset import _as_taskaware_supervised_classification_dataset
from avalanche.benchmarks.scenarios.supervised import class_incremental_benchmark

from mechanistic_avalanche.datasets.feature_dataset import *


def get_custom_benchmark(args, experiment_dir):
    if args.dataset == "random":
        classes, classes_json = generate_random_classes(
            "uniform", args.sparsity, args.n_classes,
            args.n_feats, args.n_tasks,
            permute_importances=args.permuted_importance,
            equal_importances=args.equal_importance,
            activation_overlap=args.activation_overlap,
            importance_overlap=args.importance_overlap
        )

        # Store the classes in a json file for debugging
        dataset_json = os.path.join(
            experiment_dir, "logs", "random_classes.json")
        with open(dataset_json, 'w') as f:
            json.dump(classes_json, f, indent=4)
    elif args.dataset.endswith(".json"):
        dataset_json = args.dataset
        if not os.path.exists(dataset_json):
            raise FileNotFoundError(f"Dataset file {dataset_json} not found.")
        with open(dataset_json, 'r') as f:
            data = json.load(f)
        classes = create_classes_from_dict(data)
    else:
        raise ValueError(f"Dataset {args.dataset} not supported.")

    dataset = FeatureDataset(classes, args.T, task_transformation=ReconstructionTask())
    dataset = _as_taskaware_supervised_classification_dataset(dataset)

    benchmark = class_incremental_benchmark(
        {'train': dataset, 'test': dataset},
        num_experiences=args.n_tasks,
        class_order=[i for i in range(args.n_classes)],
    )

    return benchmark


__all__ = [
    "get_custom_benchmark",
]