#!/bin/bash

uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
--results_dir results_original/results/crosscoder_intervention \
--plot_save_dir results/crosscoder_intervention_forgetting \
--output_format pdf

uv run python /users/psi/smasipca/Projects/mechanistic_continual_learning/generate_forgetting_plots.py \
--results_dir results_original/results/crosscoder_seq1 \
--plot_save_dir results/crosscoder_seq1_forgetting \
--output_format pdf