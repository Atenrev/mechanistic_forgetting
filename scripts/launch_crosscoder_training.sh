experiment=CIFAR10_5tasks
architecture=TopKSAE
sparse_factor=6
task_sequence=1
layer_hidden_states=-1

for method in "ER" "EWC" "LwF"; do
    for seed_id in {0..3}; do
        condor_send --mem 64 --gpu_name "4080" -c "PATH=\$HOME/.local/bin:\$PATH \
                CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
                uv run main_crosscoder_analysis.py all \
                    --experiment $experiment \
                    --architecture $architecture \
                    --sparse_factor $sparse_factor \
                    --task_sequence $task_sequence \
                    --layer_hidden_states $layer_hidden_states \
                    --checkpoints_dir checkpoints_avalanche/ci_$method \
                    --seed_id $seed_id "
    done
done

# condor_send --gpu_name "4080" -c "PATH=\$HOME/.local/bin:\$PATH \
#             CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
#             uv run main_crosscoder_analysis.py analyze \
#                 --experiment $experiment \
#                 --architecture $architecture \
#                 --sparse_factor $sparse_factor \
#                 --task_sequence $task_sequence \
#                 --layer_hidden_states $layer_hidden_states \
#                 --seeds 0, 1, 2, 3 \
#                 --output_dir results_new/crosscoder"