experiment=CIFAR10_5tasks
task_sequence=1

for plugin in "" "EWC" "LwF" "ER"; do
    for seed_id in {0..3}; do
        condor_send --mem 16 --gpu_name "4080" -c "PATH=\$HOME/.local/bin:\$PATH \
                CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES#CUDA} \
                uv run main_avalanche.py \
                    --experiment $experiment \
                    --task_sequence $task_sequence \
                    --seed_id $seed_id \
                    --plugins $plugin \
                    --checkpoints_dir checkpoints_avalanche/ci_$plugin"
    done
done