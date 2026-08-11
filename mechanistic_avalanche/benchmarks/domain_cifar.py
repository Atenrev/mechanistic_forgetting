import random
import numpy as np

from pathlib import Path
from typing import Optional, Union, Any

from torch.utils.data import Subset
from torchvision import datasets, transforms
from avalanche.benchmarks import benchmark_from_datasets, CLScenario
from avalanche.benchmarks.utils.classification_dataset import (
    _as_taskaware_supervised_classification_dataset,
)


class CIFAR100Coarse(datasets.CIFAR100):
    """
    This is a CIFAR-100 dataset with coarse labels.
    The CIFAR-100 dataset contains 100 classes, but we group them into 20
    superclasses (coarse labels) for the purpose of this benchmark.

    Taken from: https://github.com/ryanchankh/cifar100coarse/
    """

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super(CIFAR100Coarse, self).__init__(
            root, train, transform, target_transform, download)

        # update labels
        coarse_labels = np.array([4,  1, 14,  8,  0,  6,  7,  7, 18,  3,
                                  3, 14,  9, 18,  7, 11,  3,  9,  7, 11,
                                  6, 11,  5, 10,  7,  6, 13, 15,  3, 15,
                                  0, 11,  1, 10, 12, 14, 16,  9, 11,  5,
                                  5, 19,  8,  8, 15, 13, 14, 17, 18, 10,
                                  16, 4, 17,  4,  2,  0, 17,  4, 18, 17,
                                  10, 3,  2, 12, 12, 16, 12,  1,  9, 19,
                                  2, 10,  0,  1, 16, 12,  9, 13, 15, 13,
                                  16, 19,  2,  4,  6, 19,  5,  5,  8, 19,
                                  18,  1,  2, 15,  6,  0, 17,  8, 14, 13])
        self.fine_targets = np.array(self.targets)
        self.targets = coarse_labels[self.targets]

        # update classes
        self.classes = [['beaver', 'dolphin', 'otter', 'seal', 'whale'],
                        ['aquarium_fish', 'flatfish', 'ray', 'shark', 'trout'],
                        ['orchid', 'poppy', 'rose', 'sunflower', 'tulip'],
                        ['bottle', 'bowl', 'can', 'cup', 'plate'],
                        ['apple', 'mushroom', 'orange', 'pear', 'sweet_pepper'],
                        ['clock', 'keyboard', 'lamp', 'telephone', 'television'],
                        ['bed', 'chair', 'couch', 'table', 'wardrobe'],
                        ['bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach'],
                        ['bear', 'leopard', 'lion', 'tiger', 'wolf'],
                        ['bridge', 'castle', 'house', 'road', 'skyscraper'],
                        ['cloud', 'forest', 'mountain', 'plain', 'sea'],
                        ['camel', 'cattle', 'chimpanzee', 'elephant', 'kangaroo'],
                        ['fox', 'porcupine', 'possum', 'raccoon', 'skunk'],
                        ['crab', 'lobster', 'snail', 'spider', 'worm'],
                        ['baby', 'boy', 'girl', 'man', 'woman'],
                        ['crocodile', 'dinosaur', 'lizard', 'snake', 'turtle'],
                        ['hamster', 'mouse', 'rabbit', 'shrew', 'squirrel'],
                        ['maple_tree', 'oak_tree', 'palm_tree', 'pine_tree', 'willow_tree'],
                        ['bicycle', 'bus', 'motorcycle', 'pickup_truck', 'train'],
                        ['lawn_mower', 'rocket', 'streetcar', 'tank', 'tractor']]


# Default transform
_default_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])


def domain_incremental_cifar100(
    dataset_root: Union[str, Path],
    n_experiences: int = 5,
    train_transform: Optional[Any] = _default_transform,
    eval_transform: Optional[Any] = _default_transform,
    seed: int = 0,
    train: bool = True,
) -> CLScenario:
    assert n_experiences == 5, "This setup assumes 5 experiences (1 fine-class per superclass)."

    dataset = CIFAR100Coarse(root=dataset_root, train=train, download=True)
    fine_targets = np.array(dataset.fine_targets)
    coarse_targets = np.array(dataset.targets)

    # Map from coarse label -> list of indices per fine-class
    coarse_to_fine = {i: {} for i in range(20)}
    for idx, (fine, coarse) in enumerate(zip(fine_targets, coarse_targets)):
        if fine not in coarse_to_fine[coarse]:
            coarse_to_fine[coarse][fine] = []
        coarse_to_fine[coarse][fine].append(idx)

    # Fix randomness
    random.seed(seed)
    for coarse in coarse_to_fine:
        fine_classes = list(coarse_to_fine[coarse].keys())
        random.shuffle(fine_classes)
        coarse_to_fine[coarse] = [coarse_to_fine[coarse][fc]
                                  for fc in fine_classes]

    # Create 5 experiences, each with one fine-class per coarse class
    experiences = [[] for _ in range(n_experiences)]
    for coarse in range(20):
        for i in range(n_experiences):
            fine_class_samples = coarse_to_fine[coarse][i]
            experiences[i].extend(fine_class_samples)

    # Wrap into Avalanche datasets
    datasets = []
    for indices in experiences:
        subset = Subset(dataset, indices)
        avalanche_dataset = _as_taskaware_supervised_classification_dataset(
            subset, transform=train_transform if train else eval_transform
        )
        datasets.append(avalanche_dataset)

    return benchmark_from_datasets(train=datasets, test=datasets)


__all__ = [
    "domain_incremental_cifar100",
    "CIFAR100Coarse",
]


# Usage example
if __name__ == "__main__":
    scenario = domain_incremental_cifar100(
        dataset_root="./data",
        n_experiences=5,
        seed=42,
    )

    for exp_id, exp in enumerate(scenario.train_stream):
        print(
            f"Experience {exp_id} - #Samples: {len(exp.dataset)} - Superclass Labels: {set(exp.dataset.targets)}")
        print(f"Fine-class labels: {set(exp.dataset.fine_targets)}")
