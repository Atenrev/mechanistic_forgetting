# Toy Model Experiments (Feature-Reader Model)

This module implements the feature-reader model for studying mechanistic causes of catastrophic forgetting in continual learning. It provides a controlled environment to validate theoretical predictions about how encoder representations and task-specific readouts interact during sequential learning.

## Overview

The feature-reader model consists of:
- A shared encoder $\Phi \in \mathbb{R}^{m \times n}$ mapping $n$ input features to an $m$-dimensional activation space
- Task-specific linear heads $\mathbf{w}_t$ for regression

This simple architecture allows us to isolate and study the key mechanisms of forgetting:
- **Fading**: Reduction in feature vector norms over time
- **Overlap**: Increased interference between feature representations
- **Misalignment**: Changes in readout sensitivity ($\gamma$)

## Quick Start

### Basic Usage

```bash
# Run with default settings (full overlap)
python main_toy_model.py

# Run with disjoint features (no overlap - best case)
python main_toy_model.py --overlap 0.0

# Run with multiple seeds
python main_toy_model.py --seeds 1 42 100

# Run a 2D overlap/importance grid sweep
python main_toy_model.py --grid_steps 5 --seeds 1 42

# Study effect of encoder depth
python main_toy_model.py --phi_depth 5 --study_layer 3
```

### Reproducing Paper Experiments

```bash
# Worst-case scenario (full overlap, different importance)
python main_toy_model.py --overlap 1.0 --importance 0.0 --n_epochs 10000

# Best-case scenario (no overlap)
python main_toy_model.py --overlap 0.0 --importance 0.0 --n_epochs 10000

# Effect of number of heads on capacity forgetting
python main_toy_model.py --n_heads 5 --overlap 1.0

# Effect of depth on forgetting
python main_toy_model.py --phi_depth 7 --overlap 1.0
```

## Command-Line Arguments

### Model Architecture

| Argument | Default | Description |
|----------|---------|-------------|
| `--m_dims` | 10 | Embedding dimension (activation space size) |
| `--total_features` | 80 | Total number of input features |
| `--n_tasks` | 5 | Number of sequential tasks |
| `--n_heads` | 1 | Number of output heads per task |
| `--phi_depth` | 1 | Number of layers in the encoder $\Phi$ |
| `--phi_nonlinear` | False | Enable ReLU activations between encoder layers |
| `--study_layer` | 1 | Layer index to analyze (1-indexed) |

### Training Configuration

| Argument | Default | Description |
|----------|---------|-------------|
| `--n_epochs` | 10000 | Training epochs per task |
| `--n_samples` | 20000 | Number of samples per task |
| `--train_heads` | True | Whether to train the task heads |
| `--no-train_heads` | - | Keep heads fixed during training |

### Task Configuration

| Argument | Default | Description |
|----------|---------|-------------|
| `--overlap` | 1.0 | Feature overlap: 1.0 (shared) or 0.0 (disjoint) |
| `--importance` | 0.0 | Importance sharing: 0.0 (task-specific $\beta$) or 1.0 |
| `--alpha` | None | Cosine similarity between consecutive heads (if set) |

### Experiment Settings

| Argument | Default | Description |
|----------|---------|-------------|
| `--seeds` | `[1, 1917]` | Random seeds for reproducibility |
| `--output_dir` | `results/toy_model` | Output directory for results |
| `--grid_steps` | `None` | Optional sweep resolution in `[0, 1]` for both overlap and importance |
| `--overlap_values` | `None` | Optional explicit overlap values for sweep mode |
| `--importance_values` | `None` | Optional explicit importance values for sweep mode |

### Parameters used in the paper experiments:

To replicate the results described in the paper, ensure the following parameters are used:

| Parameter | Value | Paper Description |
| :--- | :--- | :--- |
| **Encoder Architecture** | 1-Layer Linear |
| **Embedding Dim ($m$)** | 20 |
| **Total Features ($n$)** | 80 |
| **Number of Heads** | 5 |
| **Tasks** | 5 |
| **Optimizer** | Adam |
| **Loss Function** | MSE |
| **Epochs** | 10,000 |
| **Samples per Task** | 100,000 |


## Module Structure

```
toy_experiments/
├── __init__.py
├── cli.py              # Command-line interface and argument parsing
├── data.py             # Synthetic data generation
├── experiment.py       # Experiment orchestration
├── metrics.py          # Capacity, gamma, and accuracy metrics
├── model.py            # ContinualLearningModel definition
├── theory.py           # Theoretical bound computations
├── training.py         # Training and evaluation utilities
└── visualization.py    # Plotting and CSV export
```

### Key Components

#### `model.py` - ContinualLearningModel

The neural network architecture with:
- **Encoder**: Multi-layer network $\Phi$ mapping input features to embeddings
- **Heads**: Task-specific linear layers for regression

```python
from toy_experiments.model import ContinualLearningModel

model = ContinualLearningModel(
    n_features=80,      # Input dimension
    m_dims=20,          # Embedding dimension
    n_tasks=5,          # Number of tasks
    n_heads_per_task=1, # Heads per task
    phi_depth=1,        # Encoder depth
    phi_nonlinear=False # No ReLU (linear encoder)
)
```

#### `data.py` - Data Generation

Generates synthetic regression data with controlled:
- **Sparsity**: 90% of features are zero per sample
- **Activation patterns**: Which features are active per task
- **Importance vectors**: Task-specific $\beta$ coefficients

```python
from toy_experiments.data import generate_task_data, create_task_beta

# Generate data for a task
F, y = generate_task_data(
    n_features=80,
    n_samples=20000,
    task_beta=beta,
    activation_pattern=[0, 1, 2, 3],  # Active feature indices
    activation_sparsity=0.9
)
```

#### `metrics.py` - Analysis Metrics

Computes key metrics for analyzing forgetting:

| Metric | Description | Function |
|--------|-------------|----------|
| **Capacity** | $C_i = \|\Phi_i\|^2 / \|G_i\|^2$ | `compute_capacity()` |
| **Normalized Capacity** | $\hat{C}_i = 1 / \sum_j (\hat{\phi}_i^\top \hat{\phi}_j)^2$ | `compute_capacity_norm()` |
| **Gamma** | $\gamma_i = \phi_i^\top w$ (probe sensitivity) | `compute_gamma_evolution_filtered()` |
| **Norm** | $\|\phi_i\|$ (feature vector magnitude) | `compute_norms_evolution_filtered()` |
| **Accuracy** | $1 / (1 + \text{MSE})$ | `compute_accuracy_evolution()` |

#### `theory.py` - Theoretical Bounds

Implements the theoretical bounds from the paper:
- **Exact loss change** (Eq. 9): $\Delta L^{(A)} = \frac{1}{2} \|\alpha \cdot v^{(B)} - v^{(A)}\|^2_{\Sigma^{(A)}}$
- **Spectral upper bound** (Eq. 10): $\Delta L^{(A)} \leq \frac{1}{2} \|\Sigma^{(A)}\|_2 (|\alpha| \|v^{(B)}\| + \|v^{(A)}\|)^2$

```python
from toy_experiments.theory import compute_theoretical_bound

exact, bound, components = compute_theoretical_bound(
    tasks_data, phi, head_weights,
    task_A_idx=0,  # Affected task
    task_B_idx=1   # Interfering task
)
```

## Output Files

Results are saved to `results/toy_model/<experiment_name>/`:

| File | Description |
|------|-------------|
| `metrics_all.csv` | Aggregated metrics across seeds |
| `theoretical_validation.csv` | Theory vs. empirical comparison |
| `theoretical_validation.png` | Validation plots |
| `accuracy.png` | Accuracy evolution per task |
| `capacity_norm.png` | Normalized capacity evolution |
| `norm.png` | Feature norm evolution |
| `gamma.png` | Probe sensitivity evolution |

## Experimental Conditions

### Overlap Types

- **`full`** (worst case): All features are active for all tasks ($\Sigma_{i,j} > 0 \; \forall i,j$). When tasks share features but have different importance vectors $\beta^{(t)}$, this creates misaligned task vectors.

- **`none`** (best case): Disjoint feature sets per task. Features from task A have $\Sigma^{(B)}_{ii} \approx 0$, preventing gradient updates to those features during task B training.

### Importance Sharing

- **`different`**: Each task has a unique $\beta$ vector sampled from $\mathcal{N}(0, 1)$
- **`shared`**: All tasks use the same $\beta$ vector

## Forgetting Metric (F)

The forgetting score quantifies degradation of a metric across previously learned tasks:

$$R_{i,t} = \frac{M_{i,t}}{M_{i,i}}$$

where $M_{i,i}$ is the metric value for task $i$ immediately after training, and $M_{i,t}$ is the value after training on task $t > i$.

The average forgetting at step $t$ is:

$$F = \frac{1}{t-1} \sum_{i=1}^{t-1} (1 - R_{i,t})$$

A value of $F = 1$ indicates complete forgetting; $F = 0$ indicates no forgetting.

## Key Findings

The experiments validate several theoretical predictions:

1. **Shared features cause forgetting**: `full` overlap leads to complete accuracy loss, while `none` exhibits no forgetting.

2. **Capacity degradation from fading**: In `full` overlap, feature norms decrease (fading), which is the primary cause of capacity loss until the last task. Additionally, we observe readout misalignment indicated by increasing $\gamma$ values.

3. **Readout saturation**: More heads increase the gradient signal coverage, worsening both overlap and fading.

4. **Depth amplifies fading**: Deeper encoders cause more severe norm reduction in `full` overlap, likely because gradient descent favors scaling down features as a low-cost adaptation strategy.

## Example: Running a Complete Experiment

```python
from toy_experiments.experiment import run_experiments

results = run_experiments(
    m_dims=20,
    n_tasks=5,
    total_features=80,
    n_epochs=10000,
    n_samples=20000,
    overlap_type='full',
    importance_sharing='different',
    n_heads=1,
    phi_depth=1,
    phi_nonlinear=False
)

# Access results
print(f"Final test losses: {results['test_loss']}")
print(f"Capacity evolution: {results['capacity']}")
print(f"Accuracy evolution: {results['accuracy']}")
```

## Related Documentation

- [ViT Avalanche Experiments](vit_avalanche.md) - Experiments with Vision Transformers
