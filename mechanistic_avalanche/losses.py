import torch


class WeightedMSELoss():
    def __init__(self):
        pass
    
    def __call__(self, output, target, weights=None):
        if weights is None:
            weights = torch.ones_like(target)
        
        weights = weights.to(output.device)
        return torch.mean(weights * (output - target) ** 2)
    
    
__all__ = [
    "WeightedMSELoss"
]