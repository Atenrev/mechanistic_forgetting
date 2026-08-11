#!/bin/bash

for lr in 1e-2 1e-3 1e-4 1e-5; do
    condor_send --gpu_name "3080" -c "CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
    python /users/psi/smasipca/Projects/continual_superposition/analyze_classifier.py \
    --lr_finetune $lr \
    --seeds 1 7 42 1714 1917"
done
