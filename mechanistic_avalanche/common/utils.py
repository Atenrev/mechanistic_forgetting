import torch
import numpy as np
import random


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)  # If using CUDA
    torch.cuda.manual_seed_all(seed)  # If using multi-GPU
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True  # Ensures deterministic behavior
    # Disables optimization for reproducibility
    torch.backends.cudnn.benchmark = False


def convert_to_serializable(obj):
    """ Recursively converts numpy objects into JSON serializable types. """
    if isinstance(obj, np.ndarray):
        return obj.tolist()  # Convert ndarray to list
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()  # Convert numpy int/float to Python int/float
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    elif isinstance(obj, set):
        return list(obj)  # Convert set to list
    else:
        return obj  # Default case


def compute_class_similarity(dataset1: torch.Tensor, dataset2: torch.Tensor):
    """
    Computes the Jensen-Shannon divergence between two datasets.

    Args:
        dataset1 (torch.Tensor): The first dataset.
        dataset2 (torch.Tensor): The second dataset.

    Returns:
        divergence (float): The Jensen-Shannon divergence between the two datasets.
    """
    kl = torch.nn.KLDivLoss(reduction='batchmean')
    p = torch.softmax(dataset1, dim=0)
    q = torch.softmax(dataset2, dim=0)
    m = 0.5 * (p + q)
    divergence = 0.5 * (kl(p.log(), m) + kl(q.log(), m))
    return divergence.item()


def compute_weight_matrix_column_norms(weight_matrix):
    return torch.norm(weight_matrix, dim=0).cpu().detach().numpy()


def compute_geometry_misalignment(weight_matrix1, weight_matrix2):
    """
    Computes the geometry misalignment between two weight matrices
    by computing the cosine distance between their columns:

    \mathcal{G}(W^{(t-1)}, W^{(t)}) = \sum_i \frac{W^{(t-1)}_i \cdot W^{(t)}_i}{||W^{(t-1)}_i|| \cdot ||W^{(t)}_i||}

    Args:
        weight_matrix1 (torch.Tensor): The first weight matrix.
        weight_matrix2 (torch.Tensor): The second weight matrix.

    Returns:
        similarity (float): The cosine distance between the two weight matrices.
    """
    distance = 0

    for w_i, w_j in zip(weight_matrix1.T, weight_matrix2.T):
        pre_dist = 1 - torch.cosine_similarity(w_i, w_j, dim=0)
        pre_dist = torch.clamp(pre_dist, min=0)
        distance += pre_dist

    return distance.cpu().detach().numpy()


def compute_geometry_scale_misalignment(weight_matrix1, weight_matrix2):
    """
    Computes the geometry scale misalignment between two weight matrices
    by computing the difference of their norms:

    \mathcal{G}(W^{(t-1)}, W^{(t)}) = \sum_i ||W^{(t-1)}_i|| - ||W^{(t)}_i||

    Args:
        weight_matrix1 (torch.Tensor): The first weight matrix.
        weight_matrix2 (torch.Tensor): The second weight matrix.

    Returns:
        scale_misalignment (float): The scale misalignment between the two weight matrices.
    """
    scale_misalignment = 0

    for w_i, w_j in zip(weight_matrix1.T, weight_matrix2.T):
        scale_misalignment += torch.abs(torch.norm(w_i) - torch.norm(w_j))

    return scale_misalignment.cpu().detach().numpy()


def compute_neurons_drift(weight_matrix1, weight_matrix2):
    """
    Computes the drift of neurons between two weight matrices
    by computing the cosine distance between their rows:

    \mathcal{D}(W^{(t-1)}, W^{(t)}) = \sum_i W^{(t-1)}_{i,:} \cdot W^{(t)}_{i,:}

    Args:
        weight_matrix1 (torch.Tensor): The first weight matrix.
        weight_matrix2 (torch.Tensor): The second weight matrix.

    Returns:
        drift (float): The cosine distance between the two weight matrices.
    """
    drift = 0

    for w_i, w_j in zip(weight_matrix1, weight_matrix2):
        pre_dist = 1 - torch.cosine_similarity(w_i, w_j, dim=0)
        pre_dist = torch.clamp(pre_dist, min=0)
        drift += pre_dist

    return drift.cpu().detach().numpy()


def compute_fractional_dims(h):
    fractional_dims = []

    for h_i in h.T:
        # numerator = torch.norm(h_i) ** 2
        # h_i_hat = h_i / torch.norm(h_i)
        # denominator = torch.sum((h_i_hat @ h) ** 2) + 1e-5
        numerator = (h_i @ h_i) ** 2
        denominator = torch.sum((h_i @ h) ** 2) + 1e-5
        fractional_dims.append(
            (numerator / denominator).cpu().detach().numpy())

    return fractional_dims


def compute_fractional_dirs(h):
    fractional_dims = []

    for h_i in h.T:
        h_i_hat = h_i / torch.norm(h_i)
        numerator = torch.norm(h_i_hat) ** 2
        h_hat = h / torch.norm(h, dim=0)
        denominator = torch.sum((h_i_hat @ h_hat) ** 2) + 1e-5
        fractional_dims.append(
            (numerator / denominator).cpu().detach().numpy())

    return fractional_dims


def compute_interference_metric(h):
    """
    Implements an interference metric based on the following formula:
    I = 1/2 * sum_i sum{i\nej} Vi^TVj

    Returns the positive and negative interference values.

    Args:
        h (torch.Tensor): The weight matrix of the model.

    Returns:
        positive_interference (float): The positive interference value.
        negative_interference (float): The negative interference value.
    """
    positive_interference = []
    negative_interference = []

    for i, h_i in enumerate(h.T):
        for j, h_j in enumerate(h.T):
            if i == j:
                continue

            # numerator = torch.min(torch.norm(h_i), torch.norm(h_j))
            # denominator = torch.max(torch.norm(h_i), torch.norm(h_j))
            # interference = (numerator / denominator) * (h_i @ h_j)
            interference = h_i @ h_j

            if interference > 0:
                positive_interference.append(
                    interference.cpu().detach().numpy())
            else:
                negative_interference.append(
                    interference.cpu().detach().numpy())

    positive_value = 0.5 * np.sum(positive_interference)
    negative_value = 0.5 * np.abs(np.sum(negative_interference))
    combined_value = positive_value + negative_value

    return positive_value, negative_value, combined_value


def compute_capacity(h):
    capacities = []

    for h_i in h.T:
        numerator = (h_i @ h_i) ** 2
        denominator = torch.sum((h_i @ h) ** 2) + 1e-5
        capacities.append((numerator / denominator).cpu().detach().numpy())
    
    return np.mean(capacities)


def compute_unnormalized_capacity(h):
    capacities = []

    for h_i in h.T:
        numerator = (h_i @ h_i) ** 2
        capacities.append(numerator.cpu().detach().numpy())

    return np.sum(capacities)


def find_almost_orthogonal_groups(matrix, threshold=85):
    device = matrix.device
    matrix = torch.tensor(matrix, dtype=torch.float32)
    n = matrix.shape[1]

    # Compute dot product matrix (excluding self-dot products)
    dot_products = torch.mm(matrix.t(), matrix)

    # Compute the angle between each pair of vectors
    norms = torch.sqrt(torch.diag(dot_products))
    dot_products /= norms
    dot_products /= norms.view(-1, 1)
    dot_products = torch.clamp(dot_products, -1.0, 1.0)
    dot_products = torch.acos(torch.abs(dot_products))
    # To degrees
    dot_products = torch.rad2deg(dot_products)

    # Identify almost-orthogonal pairs (dot product ≈ 0, ignoring diagonal)
    non_orthogonal = (torch.abs(dot_products) < threshold) & (
        ~torch.eye(n, dtype=torch.bool, device=device))

    # Group vectors based on non-almost-orthogonality
    groups = []
    visited = set()

    for i in range(n):
        if i in visited:
            continue

        group = set([i])
        stack = [i]

        while stack:
            v = stack.pop()
            for j in range(n):
                if non_orthogonal[v, j].item() and j not in group:
                    group.add(j)
                    stack.append(j)

        groups.append(sorted(group))
        visited.update(group)

    return groups


def compute_weight_matrix_column_angles_distribution(weight_matrix):
    dot_prods = torch.matmul(weight_matrix.t(), weight_matrix)
    col_norms = torch.sqrt(torch.diag(dot_prods))

    # Normalize dot product matrix
    dot_prods = dot_prods / torch.outer(col_norms, col_norms)
    dot_prods = dot_prods.detach()
    angles = torch.rad2deg(torch.acos(dot_prods))

    # Ignore the diagonal elements
    angles = angles[~torch.eye(angles.shape[0], dtype=bool)]

    return angles.cpu().numpy()


__all__ = [
    'set_seed',
    'convert_to_serializable',
    'compute_class_similarity',
    'compute_weight_matrix_column_norms',
    'compute_fractional_dims',
    'compute_interference_metric',
    'compute_capacity',
    'compute_unnormalized_capacity',
    'find_almost_orthogonal_groups',
    'compute_weight_matrix_column_angles_distribution',
    'compute_geometry_misalignment',
    'compute_geometry_scale_misalignment'
]
