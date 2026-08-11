"""
ViT Transforms for Avalanche benchmarks.
Provides image preprocessing transforms compatible with ViT models.
"""

from typing import Tuple, Optional, List
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
    Grayscale,
)

try:
    from transformers import ViTImageProcessor
    _processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    DEFAULT_IMAGE_MEAN = list(_processor.image_mean)
    DEFAULT_IMAGE_STD = list(_processor.image_std)
except Exception:
    # Fallback to ImageNet normalization if transformers is not available
    DEFAULT_IMAGE_MEAN = [0.485, 0.456, 0.406]
    DEFAULT_IMAGE_STD = [0.229, 0.224, 0.225]


def ViTTransform(
    image_size: int = 224,
    image_mean: Optional[List[float]] = None,
    image_std: Optional[List[float]] = None,
    train_augmentation: bool = True
) -> Tuple[Compose, Compose]:
    """
    Get train and test transforms for ViT models.
    
    Args:
        image_size: Target image size (default: 224)
        image_mean: Normalization mean (default: ViT processor mean)
        image_std: Normalization std (default: ViT processor std)
        train_augmentation: Whether to apply augmentation during training
        
    Returns:
        Tuple of (train_transform, test_transform)
    """
    if image_mean is None:
        image_mean = DEFAULT_IMAGE_MEAN
    if image_std is None:
        image_std = DEFAULT_IMAGE_STD
    
    normalize = Normalize(mean=image_mean, std=image_std)
    
    if train_augmentation:
        train_transform = Compose([
            RandomResizedCrop(image_size),
            RandomHorizontalFlip(),
            ToTensor(),
            normalize,
        ])
    else:
        train_transform = Compose([
            Resize(image_size),
            CenterCrop(image_size),
            ToTensor(),
            normalize,
        ])
    
    test_transform = Compose([
        Resize(image_size),
        CenterCrop(image_size),
        ToTensor(),
        normalize,
    ])
    
    return train_transform, test_transform


def ViTGrayscaleTransform(
    image_size: int = 224,
    image_mean: Optional[List[float]] = None,
    image_std: Optional[List[float]] = None,
    train_augmentation: bool = True,
    num_output_channels: int = 3
) -> Tuple[Compose, Compose]:
    """
    Get train and test transforms for ViT models on grayscale images.
    Converts grayscale to 3 channels for ViT compatibility.
    
    Args:
        image_size: Target image size (default: 224)
        image_mean: Normalization mean
        image_std: Normalization std
        train_augmentation: Whether to apply augmentation during training
        num_output_channels: Number of output channels (default: 3)
        
    Returns:
        Tuple of (train_transform, test_transform)
    """
    if image_mean is None:
        image_mean = DEFAULT_IMAGE_MEAN
    if image_std is None:
        image_std = DEFAULT_IMAGE_STD
    
    normalize = Normalize(mean=image_mean, std=image_std)
    
    if train_augmentation:
        train_transform = Compose([
            RandomResizedCrop(image_size),
            RandomHorizontalFlip(),
            Grayscale(num_output_channels=num_output_channels),
            ToTensor(),
            normalize,
        ])
    else:
        train_transform = Compose([
            Resize(image_size),
            CenterCrop(image_size),
            Grayscale(num_output_channels=num_output_channels),
            ToTensor(),
            normalize,
        ])
    
    test_transform = Compose([
        Resize(image_size),
        CenterCrop(image_size),
        Grayscale(num_output_channels=num_output_channels),
        ToTensor(),
        normalize,
    ])
    
    return train_transform, test_transform


# Convenience functions for specific datasets
def ViTCIFAR10Transform(
    image_size: int = 224,
    train_augmentation: bool = True
) -> Tuple[Compose, Compose]:
    """Transforms for CIFAR-10 with ViT."""
    return ViTTransform(
        image_size=image_size,
        train_augmentation=train_augmentation
    )


def ViTCIFAR100Transform(
    image_size: int = 224,
    train_augmentation: bool = True
) -> Tuple[Compose, Compose]:
    """Transforms for CIFAR-100 with ViT."""
    return ViTTransform(
        image_size=image_size,
        train_augmentation=train_augmentation
    )


def ViTMNISTTransform(
    image_size: int = 224,
    train_augmentation: bool = True
) -> Tuple[Compose, Compose]:
    """Transforms for MNIST with ViT (grayscale to 3 channels)."""
    return ViTGrayscaleTransform(
        image_size=image_size,
        train_augmentation=train_augmentation
    )


def ViTFashionMNISTTransform(
    image_size: int = 224,
    train_augmentation: bool = True
) -> Tuple[Compose, Compose]:
    """Transforms for Fashion-MNIST with ViT (grayscale to 3 channels)."""
    return ViTGrayscaleTransform(
        image_size=image_size,
        train_augmentation=train_augmentation
    )
