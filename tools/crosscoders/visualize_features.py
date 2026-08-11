"""Visualize crosscoder features with top activating images and heatmaps."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent.parent.parent))

from overcomplete.visualization import evidence_top_images, overlay_top_heatmaps
from crosscoder_utilities.activations import ActivationExtractor
from crosscoder_utilities.sae import compute_codes
from mechanistic_avalanche.configs import get_experiment_config, list_experiments, SEEDS, TASK_SEQUENCES
from mechanistic_avalanche.plugins.checkpoint_plugin import check_checkpoints_exist, load_checkpoints
from mechanistic_avalanche.common.utils import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Visualize crosscoder features.")
    p.add_argument("--experiment", default="CIFAR10_5tasks", choices=list_experiments())
    p.add_argument("--seed_id", type=int, default=0)
    p.add_argument("--task_sequence", type=int, default=1)
    p.add_argument("--checkpoints_dir", default="checkpoints_avalanche")
    p.add_argument("--data_dir", default="./hagalaz/data")
    p.add_argument("--output_dir", default="./results/visualizations")
    p.add_argument("--architecture", default="TopKSAE")
    p.add_argument("--sparse_factor", type=int, default=6)
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--cmap", default="jet")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--with_evidence", action="store_true")
    p.add_argument("--per_model", action="store_true")
    return p.parse_args()


def load_sae(path, device):
    from overcomplete.sae import TopKSAE, BatchTopKSAE, JumpSAE
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt['sae_config']
    sae_cls = {"TopKSAE": TopKSAE, "BatchTopKSAE": BatchTopKSAE, "JumpSAE": JumpSAE}[cfg['architecture']]
    sae = sae_cls(input_shape=cfg['input_dim'], nb_concepts=cfg['nb_concepts'], top_k=cfg['sparse_factor'], device=device)
    sae.load_state_dict(ckpt['model_state_dict'])
    return sae.eval()


def create_task_loaders(dataset, image_size, labels_per_task, data_dir):
    from torchvision import datasets as tv
    from torch.utils.data import Subset, DataLoader
    from mechanistic_avalanche.transforms import ViTCIFAR10Transform, ViTMNISTTransform, ViTFashionMNISTTransform
    
    transforms = {"CIFAR10": ViTCIFAR10Transform, "MNIST": ViTMNISTTransform, "FASHION_MNIST": ViTFashionMNISTTransform}
    ds_cls = {"CIFAR10": tv.CIFAR10, "MNIST": tv.MNIST, "FASHION_MNIST": tv.FashionMNIST}
    
    _, transform = transforms[dataset.upper()](image_size=image_size)
    full_ds = ds_cls[dataset.upper()](root=data_dir, train=False, download=True, transform=transform)
    targets = list(full_ds.targets) if hasattr(full_ds.targets, '__iter__') else full_ds.targets.tolist()
    
    return [DataLoader(Subset(full_ds, [i for i, t in enumerate(targets) if t in labels]), 
                       batch_size=128, shuffle=False, num_workers=4) 
            for labels in labels_per_task]


def save_heatmaps(fig, path_prefix):
    for i, ax in enumerate(fig.axes):
        bbox = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(f"{path_prefix}_{i}.png", bbox_inches=bbox, pad_inches=0)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEEDS[args.seed_id])
    
    config = get_experiment_config(args.experiment)
    save_dir = os.path.join(args.checkpoints_dir, f"seq_{args.task_sequence}", args.experiment, str(args.seed_id))
    labels_per_task = TASK_SEQUENCES[args.task_sequence]
    num_tasks = len(labels_per_task)
    
    if not check_checkpoints_exist(save_dir, num_tasks):
        return print(f"Checkpoints not found in {save_dir}")
    
    checkpoints = load_checkpoints(save_dir, num_tasks, verbose=True)
    sae = load_sae(os.path.join(save_dir, f"{args.architecture}_{args.sparse_factor}_{args.layer}.pt"), device)
    
    with open(os.path.join(save_dir, f"{args.architecture}_{args.sparse_factor}_{args.layer}_importance.json")) as f:
        importance = json.load(f)
    
    features = {i: torch.tensor(importance[str(i)]).topk(args.top_k).indices.tolist() for i in range(num_tasks)}
    loaders = create_task_loaders(config.dataset, config.model_config.image_size, labels_per_task, args.data_dir)
    extractor = ActivationExtractor(config.model_config, [len(labels_per_task[0])] * num_tasks, str(device))
    img_size, patch_size = config.model_config.image_size, config.model_config.patch_size
    
    # Precompute activations and codes for each dataloader
    all_codes = {}
    all_images = {}
    all_codes_per_model = {}
    for dt, loader in enumerate(loaders):
        acts = [extractor.extract_from_checkpoint(checkpoints[j+1], loader, j, args.layer) for j in range(num_tasks)]
        all_images[dt] = torch.cat([x for x, _ in loader], dim=0)
        all_codes[dt] = compute_codes(sae, torch.cat(acts, dim=1), img_size, patch_size, str(device))
        
        # Precompute per-model codes if needed
        if args.per_model:
            all_codes_per_model[dt] = {}
            for mi in range(num_tasks):
                zero_acts = [torch.zeros_like(a) if j != mi else a for j, a in enumerate(acts)]
                all_codes_per_model[dt][mi] = compute_codes(sae, torch.cat(zero_acts, dim=1), img_size, patch_size, str(device))
    
    for task_i, concepts in features.items():
        for rank, cid in enumerate(concepts):
            cdir = os.path.join(args.output_dir, f"task_{task_i}", f"top{rank}_concept_{cid}")
            os.makedirs(cdir, exist_ok=True)
            
            for dt in range(len(loaders)):
                codes = all_codes[dt]
                images = all_images[dt]
                
                plt.figure()
                overlay_top_heatmaps(images, codes, concept_id=cid, cmap=args.cmap, alpha=args.alpha)
                save_heatmaps(plt.gcf(), os.path.join(cdir, f"data_{dt}_heatmap"))
                plt.close()
                
                if args.with_evidence:
                    plt.figure()
                    evidence_top_images(images, codes, cid)
                    plt.savefig(os.path.join(cdir, f"data_{dt}_evidence.png"))
                    plt.close()
                
                if args.per_model:
                    for mi in range(num_tasks):
                        codes_m = all_codes_per_model[dt][mi]
                        plt.figure()
                        overlay_top_heatmaps(images, codes_m, concept_id=cid, cmap=args.cmap, alpha=args.alpha)
                        save_heatmaps(plt.gcf(), os.path.join(cdir, f"model_{mi}_data_{dt}_heatmap"))
                        plt.close()
    
    print(f"Done! Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
