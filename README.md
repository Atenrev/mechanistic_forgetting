# Putting a Face to Forgetting: Continual Learning meets Mechanistic Interpretability

This repository contains code for the paper "Putting a Face to Forgetting: Continual Learning meets Mechanistic Interpretability".

## Getting Started

```bash
git clone https://github.com/Atenrev/mechanistic_continual_learning.git
cd mechanistic_continual_learning

# Install dependencies using uv
uv python install 3.11.3
uv venv --python 3.11.3
uv sync

# Or use the setup script
source setup.sh
```

## Quick Start

### Toy Model Experiments

```bash
# Run toy model with default settings
python main_toy_model.py

# With disjoint features (no overlap)
python main_toy_model.py --overlap 0.0

# 2D grid sweep over overlap/importance (3x3 grid)
python main_toy_model.py --grid_steps 3 --seeds 1 42
```

### ViT Experiments with Crosscoder Analysis

```bash
# 1. Train ViT model
python main_avalanche.py --experiment CIFAR10_5tasks --seed_id 0

# 2. Train crosscoder and compute statistics
python main_crosscoder_analysis.py train --experiment CIFAR10_5tasks --seed_id 0
python main_crosscoder_analysis.py stats --experiment CIFAR10_5tasks --seed_id 0

# 3. Analyze metrics across seeds
python main_crosscoder_analysis.py analyze --experiment CIFAR10_5tasks --seeds 0 1 2 3
```

### Generate Comparison and Forgetting Plots

You can generate comparative plots with the following:

```bash
# From toy model results
python generate_forgetting_plots.py --results_dir results/toy_model

# From crosscoder analysis results
python generate_forgetting_plots.py --results_dir results/crosscoder
```

Works with both toy model and crosscoder results. Inside the results_dir, the script expects subdirectories for each experiment containing the relevant data files.

## Documentation

- [Toy Model Experiments](docs/toy_experiments.md) - Feature-reader model for studying forgetting mechanisms
- [ViT Avalanche Experiments](docs/vit_avalanche.md) - Vision Transformer experiments with crosscoder analysis

## Project Structure

```
├── main_avalanche.py              # ViT training with Avalanche
├── main_crosscoder_analysis.py    # Crosscoder analysis (train/stats/analyze)
├── toy_model_training.py          # Toy model experiments
├── mechanistic_avalanche/         # Avalanche integration modules
├── crosscoder_utilities/          # Crosscoder/SAE analysis package
├── toy_experiments/               # Toy model modules
└── docs/                          # Documentation
```
