# ViT Continual Learning with Avalanche

This module provides infrastructure for running Vision Transformer (ViT) experiments with crosscoder analysis using the Avalanche continual learning framework.

## Quick Start

### 1. Train ViT Model

```bash
# List available experiments
python main_avalanche.py --experiment CIFAR10_5tasks --help

# Run a predefined experiment (trains model and saves checkpoints)
python main_avalanche.py --experiment CIFAR10_5tasks --seed_id 0 --task_sequence 1

# Debug mode (2 epochs per task)
python main_avalanche.py --experiment CIFAR10_5tasks --seed_id 0 --debug

# With EWC regularization
python main_avalanche.py --experiment CIFAR10_5tasks --plugins EWC --ewc_lambda 1.0
```

### 2. Train Crosscoder/SAE and Compute Statistics

```bash
# Train SAE on model checkpoints
python main_crosscoder_analysis.py train --experiment CIFAR10_5tasks --seed_id 0

# Compute statistics (importance, betas, variances)
python main_crosscoder_analysis.py stats --experiment CIFAR10_5tasks --seed_id 0

# Or run both in sequence
python main_crosscoder_analysis.py all --experiment CIFAR10_5tasks --seed_id 0
```

### 3. Analyze Metrics Evolution Across Seeds

```bash
# Run metrics evolution analysis across multiple seeds
python main_crosscoder_analysis.py analyze \
    --experiment CIFAR10_5tasks \
    --seeds 0 1 2 3 \
    --top_k_features 5 \
    --output_dir results/crosscoder
```

### 4. Regenerate Plots from Existing CSV

```bash
# Regenerate plots in a different format (e.g., png) from existing results
python main_crosscoder_analysis.py plot \
    --metrics_csv results/crosscoder/exp=.../metrics_all.csv \
    --fig_format png \
    --fig_size 1.3 1.1
```

## Project Structure

```
mechanistic_continual_learning/
├── main_avalanche.py              # ViT training with Avalanche
├── main_crosscoder_analysis.py    # Unified crosscoder analysis entrypoint
│
├── mechanistic_avalanche/         # Avalanche integration
│   ├── models/                    # ViT model with multi-head support
│   ├── strategies/                # Avalanche training strategies
│   ├── plugins/                   # Checkpoint and crosscoder plugins
│   ├── transforms/                # Image transforms for ViT
│   ├── configs/                   # Experiment configurations
│   ├── loggers/                   # CSV and W&B loggers
│   └── common/                    # Utilities
│
├── crosscoder_utilities/          # Crosscoder analysis package
│   ├── __init__.py
│   ├── activations.py             # Activation extraction from checkpoints
│   ├── analysis.py                # Metrics evolution analysis runner
│   ├── cli.py                     # CLI argument parsing and commands
│   ├── data.py                    # DataLoader creation utilities
│   ├── metrics.py                 # Metrics computation (capacities, gammas, etc.)
│   ├── sae.py                     # SAE model creation and training
│   ├── statistics.py              # Importance, betas, variances computation
│   ├── stats_runner.py            # Statistics computation orchestration
│   ├── trainer.py                 # SAE training orchestration
│   └── utils.py                   # Plotting utilities
│
└── docs/
    └── vit_avalanche.md           # This documentation
```

## Command Reference

### main_avalanche.py - ViT Training

| Argument | Default | Description |
|----------|---------|-------------|
| `--experiment` | CIFAR10_5tasks | Predefined experiment configuration |
| `--seed_id` | 0 | Seed ID (0-4, indexes into SEEDS list) |
| `--task_sequence` | 1 | Task sequence / class ordering (0, 1, or 2) |
| `--checkpoints_dir` | checkpoints_avalanche | Base directory for checkpoints |
| `--plugins` | [] | CL plugins: EWC, SI, LwF, ER/Replay |
| `--ewc_lambda` | 1.0 | EWC regularization strength |
| `--si_lambda` | 1.0 | SI regularization strength |
| `--lwf_alpha` | 1.0 | LwF distillation weight |
| `--replay_size` | 500 | Replay buffer size |
| `--wandb` | False | Log to Weights & Biases |
| `--debug` | False | Debug mode (2 epochs per task) |

### main_crosscoder_analysis.py - Crosscoder Analysis

#### Subcommands

| Command | Description |
|---------|-------------|
| `train` | Train a crosscoder/SAE on model checkpoints |
| `stats` | Compute statistics from existing SAE checkpoint |
| `analyze` | Run metrics evolution analysis across seeds |
| `plot` | Regenerate plots from an existing metrics CSV |
| `all` | Run train + stats + analyze in sequence |

#### Common Arguments (all subcommands)

| Argument | Default | Description |
|----------|---------|-------------|
| `--experiment` | CIFAR10_5tasks | Experiment configuration name |
| `--seed_id` | 0 | Seed ID for train/stats commands |
| `--task_sequence` | 1 | Task sequence (class ordering) |
| `--checkpoints_dir` | checkpoints_avalanche | Base directory for checkpoints |
| `--data_dir` | ./hagalaz/data | Directory for dataset files |

#### SAE Arguments (train, stats, analyze, all)

| Argument | Default | Description |
|----------|---------|-------------|
| `--architecture` | TopKSAE | SAE architecture: TopKSAE, BatchTopKSAE, JumpSAE |
| `--sparse_factor` | 6 | SAE sparsity (top-k value) |
| `--sae_dim_multiplier` | 1.5 | Multiplier for number of SAE concepts |
| `--layer_hidden_states` | -1 | Layer to extract activations from (-1 = last) |

#### Analysis Arguments (analyze, all)

| Argument | Default | Description |
|----------|---------|-------------|
| `--seeds` | [0, 1, 2, 3] | List of seed IDs to analyze |
| `--top_k_features` | 5 | Number of top features per task |
| `--filter_unique` | False | Keep only task-unique features |
| `--output_dir` | results/crosscoder | Output directory for results |
| `--save_csv` | True | Save metrics to CSV file |
| `--save_plots` | True | Generate and save plots |
| `--fig_size` | [1.3, 1.1] | Figure size for plots |
| `--fig_format` | pdf | Figure format: png, pdf, svg |
| `--no_cache` | False | Force recomputation (ignore cache) |

#### Plotting Arguments (plot)

| Argument | Default | Description |
|----------|---------|-------------|
| `--metrics_csv` | None | **Required**: Path to metrics_all.csv |
| `--output_dir` | None | Directory to save plots (defaults to CSV dir) |
| `--fig_size` | [1.3, 1.1] | Figure size for plots (width height) |
| `--fig_format` | png | Figure format: png, pdf, svg |

## Available Predefined Experiments

| Name | Dataset | Tasks | Classes/Task | Description |
|------|---------|-------|--------------|-------------|
| CIFAR10_5tasks | CIFAR-10 | 5 | 2 | Standard CIFAR-10 split |
| MNIST_5tasks | MNIST | 5 | 2 | MNIST with 2 digits per task |
| FASHION_MNIST_5tasks | Fashion-MNIST | 5 | 2 | Fashion-MNIST split |

## Output Structure

### After ViT Training (main_avalanche.py)

```
checkpoints_avalanche/
└── seq_1/
    └── CIFAR10_5tasks/
        └── 0/                              # seed_id
            ├── config.json                 # Experiment configuration
            ├── checkpoint_task_0.pt        # Initial checkpoint
            ├── checkpoint_task_1.pt        # After task 1
            ├── checkpoint_task_2.pt        # After task 2
            ├── ...
            └── logs/
                └── training_results.csv
                └── eval_results.csv
```

### After Crosscoder Training (main_crosscoder_analysis.py train/stats)

```
checkpoints_avalanche/
└── seq_1/
    └── CIFAR10_5tasks/
        └── 0/
            ├── TopKSAE_6_-1.pt              # SAE checkpoint
            ├── TopKSAE_6_-1_importance.json # Feature importance
            ├── TopKSAE_6_-1_betas.json      # Beta coefficients
            └── TopKSAE_6_-1_variances.json  # Activation variances
```

### After Analysis (main_crosscoder_analysis.py analyze)

```
results/crosscoder/
└── exp=CIFAR10_5tasks_arch=TopKSAE_s=6_seq=1_topk=5_filterUnique=False_seeds=0-1-2-3/
    ├── metrics_all.csv                     # Aggregated metrics (mean/std)
    ├── capacities.pdf                      # Capacity evolution plot
    ├── gammas.pdf                          # Gamma evolution plot
    ├── betas.pdf                           # Beta evolution plot
    └── ...
```

## Example Workflow

```bash
# Step 1: Train models for multiple seeds
for seed in 0 1 2 3; do
    python main_avalanche.py --experiment CIFAR10_5tasks --seed_id $seed --task_sequence 1
done

# Step 2: Train crosscoders and compute statistics for each seed
for seed in 0 1 2 3; do
    python main_crosscoder_analysis.py train --experiment CIFAR10_5tasks --seed_id $seed
    python main_crosscoder_analysis.py stats --experiment CIFAR10_5tasks --seed_id $seed
done

# Step 3: Analyze metrics evolution across all seeds
python main_crosscoder_analysis.py analyze \
    --experiment CIFAR10_5tasks \
    --seeds 0 1 2 3 \
    --top_k_features 5 \
    --output_dir results/crosscoder \
    --save_csv \
    --save_plots
```

## Python API Example

```python
from crosscoder_utilities import AnalysisRunner
from mechanistic_avalanche.configs import get_experiment_config

# Load experiment config
config = get_experiment_config("CIFAR10_5tasks")

# Run analysis across seeds
runner = AnalysisRunner(
    experiment_name="CIFAR10_5tasks",
    checkpoints_dir="checkpoints_avalanche",
    task_sequence=1,
    seeds=[0, 1, 2, 3],
    architecture="TopKSAE",
    sparse_factor=6,
    top_k_features=5,
    output_dir="results/crosscoder",
)

mean, std, output_path = runner.run(
    save_csv=True,
    save_plots=True,
)
```

## Metrics Computed

The analysis computes the following metrics for each task across training stages:

| Metric | Description |
|--------|-------------|
| `capacities` | Feature capacity (interference measure) |
| `capacities_norm` | Normalized capacity using cosine similarity |
| `gammas` | Decoder-classifier alignment (γ = W_dec @ W_clf) |
| `betas` | Feature-label correlation (β = E[y·f]) |
| `capacity_gamma` | Capacity-weighted gamma |
| `norms` | Decoder weight norms |
| `cossim` | Cosine similarity between consecutive tasks |
| `activation_var` | Activation variance from covariance diagonal |

## Related Documentation

- [Toy Experiments Documentation](docs/toy_experiments.md): Details on toy model experiments, data generation, and theoretical bounds.
