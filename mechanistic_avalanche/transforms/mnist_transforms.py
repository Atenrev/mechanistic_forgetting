from typing import Optional, Tuple
from torchvision import transforms
from torchvision.transforms import Compose

def MNISTTransform(
    resize_to: Optional[int] = None, 
    n_channels: int = 1
) -> Tuple[Compose, Compose]:
    image_size = resize_to if resize_to is not None else 28
    standardize = transforms.Normalize((0.5,) * n_channels, (0.5,) * n_channels)

    transforms_list = [
        transforms.Resize(image_size, antialias=True),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ]

    if n_channels > 1:
        # Repeat the channels to match the number of input channels
        transforms_list.append(transforms.Lambda(lambda x: x.repeat(n_channels, 1, 1)))
        transforms_list.append(standardize)
    else:
        transforms_list.append(standardize)

    train_transform = transforms.Compose(transforms_list)
    return train_transform, train_transform

__all__ = [
    "MNISTTransform",
]