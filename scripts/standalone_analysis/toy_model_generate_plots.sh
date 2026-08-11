#!/bin/bash


# uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
# --results_dir results/toy_model_task_similarity \
# --plot_save_dir results/comparison_task_similarity \
# --output_format png

# uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
# --results_dir results_original/results/toy_model_nheads_no_overlap \
# --plot_save_dir results/comparison_nheads_no_overlap \
# --output_format pdf

uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
--results_dir results/toy_model_nheads_full_overlap \
--plot_save_dir results/comparison_nheads_full_overlap \
--output_format pdf

# uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
# --results_dir results/toy_model_phi_depth_9 \
# --plot_save_dir results/comparison_phi_depth \
# --output_format pdf

# uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
# --results_dir results/toy_model_full_phi_depth_9 \
# --plot_save_dir results/comparison_full_phi_depth \
# --output_format pdf
