#!/bin/bash

# # Experiments on number of heads

# # Full overlap, different importance

# for n_heads in 1 2 5 10 20 50; do
#     condor_send --gpu_name "3080" -c "PATH=\$HOME/.local/bin:\$PATH \
#     CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
#     uv run python main_toy_model.py \
#     --m_dims 20 \
#     --n_tasks 5 \
#     --total_features 80 \
#     --n_epochs 10000 \
#     --n_samples 100000 \
#     --overlap 1.0 \
#     --importance 0.5 \
#     --n_heads ${n_heads} \
#     --phi_depth 1 \
#     --seeds 1 7 42 1714 1917 \
#     --output_dir results/toy_model_nheads_full_overlap"
# done

# # No overlap

for n_heads in 1 2 5 10 20 50; do
    condor_send --gpu_name "3080" -c "PATH=\$HOME/.local/bin:\$PATH \
    CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
    uv run python main_toy_model.py \
    --m_dims 20 \
    --n_tasks 5 \
    --total_features 80 \
    --n_epochs 10000 \
    --n_samples 100000 \
    --overlap 0.0 \
    --importance 0.5 \
    --n_heads ${n_heads} \
    --phi_depth 1 \
    --seeds 1 7 42 1714 1917 \
    --output_dir results/toy_model_nheads_no_overlap"
done


# Experiments on phi depth

# No overlap, phi depth 9

# for study_layer in 1 3 5 7 9 11; do
#     condor_send --gpu_name "3080" -c "PATH=\$HOME/.local/bin:\$PATH \
#     CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
#     uv run python main_toy_model.py \
#     --m_dims 20 \
#     --n_tasks 5 \
#     --total_features 80 \
#     --n_epochs 10000 \
#     --n_samples 100000 \
#     --overlap 0.0 \
#     --importance 0.5 \
#     --n_heads 5 \
#     --phi_depth ${study_layer} \
#     --study_layer ${study_layer} \
#     --seeds 1 7 42 1714 1917 \
#     --output_dir results/toy_model_phi_depth_9"
# done

# Full overlap, phi depth 9

# for study_layer in 1 3 5 7 9 11; do
#     condor_send --gpu_name "3080" -c "PATH=\$HOME/.local/bin:\$PATH \
#     CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
#     uv run python main_toy_model.py \
#     --m_dims 20 \
#     --n_tasks 5 \
#     --total_features 80 \
#     --n_epochs 10000 \
#     --n_samples 100000 \
#     --overlap 1.0 \
#     --importance 0.5 \
#     --n_heads 5 \
#     --phi_depth ${study_layer} \
#     --study_layer ${study_layer} \
#     --seeds 1 7 42 1714 1917 \
#     --output_dir results/toy_model_full_phi_depth_9"
# done