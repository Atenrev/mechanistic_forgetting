#!/bin/bash

# This script generates comparison plots between standard and full phi architecture
# experiments, showing how cumulative and forgetting metrics evolve as phi_depth varies.

uv run python generate_comparison_plots.py \
    results/toy_model_phi_depth_9 \
    results/toy_model_full_phi_depth_9 \
    --label1 "None" \
    --label2 "Full" \
    --output_dir results/comparison_phi_depth_vs_full \
    --fig_format png \
    --fig_size 1.3 1.1
