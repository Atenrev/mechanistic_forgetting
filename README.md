# Putting a Face to Forgetting: Continual Learning meets Mechanistic Interpretability

[![arXiv](https://img.shields.io/badge/arXiv-2601.22012-b31b1b.svg)](https://arxiv.org/abs/2601.22012)
[![CoLLAs 2026](https://img.shields.io/badge/CoLLAs-2026-1f6feb.svg)](https://arxiv.org/abs/2601.22012)
[![Project page](https://img.shields.io/badge/Project-page-e6007e.svg)](https://sergimasip.com/publications/putting-face-to-forgetting/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for **"Putting a Face to Forgetting: Continual Learning meets Mechanistic Interpretability"** (CoLLAs 2026), by
[Sergi Masip](https://sergimasip.com), [Gido M. van de Ven](https://gmvandeven.github.io/), Javier Ferrando and Tinne Tuytelaars.

**TL;DR:** We explain catastrophic forgetting at the level of individual features. Forgetting happens when a feature's encoding is transformed: it **overlaps** with other features, it **fades**, or its readout becomes **misaligned**. We formalise this in a tractable toy model and show how to measure it in real networks with crosscoders.

<p align="center">
  <img src="assets/forgetting-taxonomy.png" alt="Three ways a feature can be forgotten: capacity degradation by overlap, capacity degradation by fading, and readout misalignment." width="100%">
</p>

## Key ideas

| Form of forgetting | What happens to the feature | Recoverable by retraining the readout? |
|---|---|---|
| **Capacity degradation: overlap** | Its direction starts sharing space with other features, causing interference | No |
| **Capacity degradation: fading** | Its norm shrinks and its signal weakens | No |
| **Readout misalignment** | The feature survives, but the downstream readout no longer points at it | Yes |

- In a **feature-reader toy model**, we derive how each feature is updated when training on a new task. The update depends on how predictive the feature is for that task (β), how much the probe relies on it (γ), and how often features fire together (Σ).
- **Disjoint features are safe**, while **active but uninformative features are hurt most**. This gives a mechanistic reading of the U-shaped relationship between task similarity and forgetting: intermediately similar tasks share features but pull them in conflicting directions.
- **Depth makes forgetting worse.**
- **Crosscoders** let us track the same feature across a sequence of checkpoints. In a preliminary ViT study on Split CIFAR-10, **fading** dominates.

## Getting Started

```bash
git clone https://github.com/Atenrev/mechanistic_forgetting.git
cd mechanistic_forgetting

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
├── main_toy_model.py              # Toy model experiments
├── main_avalanche.py              # ViT training with Avalanche
├── main_crosscoder_analysis.py    # Crosscoder analysis (train/stats/analyze)
├── generate_forgetting_plots.py   # Forgetting plots (toy model or crosscoder results)
├── generate_comparison_plots.py   # Comparison plots
├── regenerate_grid_heatmaps.py    # Heatmaps for grid sweeps
├── toy_experiments/               # Toy model modules
├── mechanistic_avalanche/         # Avalanche integration modules
├── crosscoder_utilities/          # Crosscoder/SAE analysis package
├── scripts/                       # Helper scripts
├── tools/                         # Utilities
├── tests/                         # Tests
└── docs/                          # Documentation
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{masip2026puttingface,
  title = {Putting a Face to Forgetting: Continual Learning meets Mechanistic Interpretability},
  author = {Masip, Sergi and van de Ven, Gido M. and Ferrando, Javier and Tuytelaars, Tinne},
  booktitle = {Proceedings of the Fifth Conference on Lifelong Learning Agents (CoLLAs)},
  publisher = {PMLR},
  year = {2026},
  eprint = {2601.22012},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2601.22012}
}
```

## Acknowledgements

This work has received funding from the Flemish Government under the Methusalem Funding Scheme (grant agreement n° METH/24/009).

## License

This project is released under the [MIT License](LICENSE).
