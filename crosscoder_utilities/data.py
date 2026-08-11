"""
Data loading utilities for crosscoder training.
"""

from torch.utils.data import DataLoader
from torchvision import datasets

from mechanistic_avalanche.transforms import (
    ViTCIFAR10Transform,
    ViTMNISTTransform,
    ViTFashionMNISTTransform,
)


def create_full_dataloader(
    dataset: str,
    image_size: int,
    batch_size: int = 128,
    train: bool = True,
    data_dir: str = "./data",
) -> DataLoader:
    """
    Create a dataloader for the full dataset (all classes).
    
    Args:
        dataset: Dataset name ("CIFAR10", "MNIST", "FASHION_MNIST")
        image_size: Image size for transforms
        batch_size: Batch size for the dataloader
        train: Whether to load training or test set
        data_dir: Directory for dataset files
        
    Returns:
        DataLoader for the full dataset
    """
    dataset_upper = dataset.upper()
    
    if dataset_upper == "CIFAR10":
        _, transform = ViTCIFAR10Transform(image_size=image_size)
        ds = datasets.CIFAR10(root=data_dir, train=train, download=True, transform=transform)
    elif dataset_upper == "MNIST":
        _, transform = ViTMNISTTransform(image_size=image_size)
        ds = datasets.MNIST(root=data_dir, train=train, download=True, transform=transform)
    elif dataset_upper in ["FASHION_MNIST", "FMNIST"]:
        _, transform = ViTFashionMNISTTransform(image_size=image_size)
        ds = datasets.FashionMNIST(root=data_dir, train=train, download=True, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
