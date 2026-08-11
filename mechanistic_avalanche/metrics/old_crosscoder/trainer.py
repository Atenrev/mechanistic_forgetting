import torch
import torch.optim as optim
import numpy as np

from tqdm import tqdm
from typing import Dict, List
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .crosscoder import Crosscoder


class CrosscoderTrainer:
    def __init__(self, model: Crosscoder, dataloader: DataLoader, device: torch.device = torch.device("cuda"),
                 epochs: int = 40, lr: float = 0.00234, l1_coeff: float = 0.0107,
                 resample_steps: int = 0):
        self.crosscoder = model
        self.dataloader = dataloader
        self.device = device
        self.total_steps = len(dataloader) * epochs
        self.step_counter = 0
        self.resample_steps = resample_steps
        
        if resample_steps > 0:
            self.steps_since_active = torch.zeros(model.n_features, dtype=torch.int64, device=device)
        else:
            self.steps_since_active = None

        # Store configuration
        self.epochs = epochs
        self.lr = lr
        self.l1_coeff = l1_coeff
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=self.lr_lambda)

    def lr_lambda(self, step):
        if step < 0.05 * self.total_steps:
            return step / (0.05 * self.total_steps)
        elif step < 0.8 * self.total_steps:
            return 1.0
        else:
            return 1.0 - (step - 0.8 * self.total_steps) / (0.2 * self.total_steps)

    def get_l1_coeff(self):
        # Linearly increases from 0 to l1_coeff over the first 0.05 * self.total_steps steps, then keeps it constant
        if self.step_counter < 0.05 * self.total_steps:
            return self.l1_coeff * self.step_counter / (0.05 * self.total_steps)
        else:
            return self.l1_coeff
        
    def resample_neurons(self, deads, activations, losses):
        """
        Resample dead neurons by reinitializing their weights and resetting optimizer state.
        From: https://github.com/science-of-finetuning/crosscoder_learning/blob/main/dictionary_learning/trainers/crosscoder.py 

        Args:
            deads: Boolean tensor indicating which neurons are dead
            activations: Input activations used for resampling
        """
        with torch.no_grad():
            # sample input to create encoder/decoder weights from
            n_resample = int(deads.sum().item())
            if n_resample == 0:
                return

            # Randomly sample n_resample activation vectors
            indices = torch.randint(0, activations.shape[0], (n_resample,), device=activations.device)
            sampled_vecs = activations[indices]  # (n_resample, input_dim_a + input_dim_b)

            # Reinitialize encoder and decoder weights for dead neurons
            # Encoder: (n_features, input_dim_a + input_dim_b)
            with torch.no_grad():
                # For encoder, reinit dead columns with sampled vectors (plus small noise)
                self.crosscoder.encoder.weight.data[deads] = sampled_vecs + 0.01 * torch.randn_like(sampled_vecs)
                # For decoder, reinit dead rows with normalized sampled vectors
                self.crosscoder.decoder.weight.data[:, deads] = torch.nn.functional.normalize(
                    sampled_vecs.t(), dim=0
                )
                # Reset encoder/decoder biases for dead neurons
                self.crosscoder.b_enc.data[deads] = 0.0
                self.crosscoder.b_dec.data[deads] = 0.0
            
            # reset Adam parameters for dead neurons
            state_dict = self.optimizer.state_dict()["state"]
            
            ## encoder weight
            state_dict[0]["exp_avg"][:, :, deads] = 0.0
            state_dict[0]["exp_avg_sq"][:, :, deads] = 0.0
            
            ## encoder bias
            state_dict[1]["exp_avg"][deads] = 0.0
            state_dict[1]["exp_avg_sq"][deads] = 0.0
            
            ## decoder weight
            state_dict[3]["exp_avg"][:, deads, :] = 0.0
            state_dict[3]["exp_avg_sq"][:, deads, :] = 0.0

    def train(self) -> Dict[str, List[float]]:
        """Train the crosscoder with paired batches"""

        self.crosscoder = self.crosscoder.to(self.device)

        history = {'total_loss': [], 'recon_loss': [], 'l1_loss': []}

        self.crosscoder.train()

        pbar = tqdm(range(self.epochs), desc="Training Crosscoder")
        for epoch in pbar:
            epoch_losses = {key: [] for key in history.keys()}

            for x_a, x_b in self.dataloader:
                x_a, x_b = x_a.to(self.device), x_b.to(self.device)

                losses = self.crosscoder.get_losses(x_a, x_b, self.get_l1_coeff())
                
                if self.steps_since_active is not None:
                    # update steps_since_active
                    self.steps_since_active[losses["deads"]] += 1

                losses['total_loss'].backward()
                clip_grad_norm_(self.crosscoder.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.step_counter += 1
                
                if self.steps_since_active is not None:
                    # Resample dead neurons if needed
                    deads = self.steps_since_active > self.resample_steps
                    if deads.any():
                        print(f"Resampling {deads.sum().item()} dead neurons at step {self.step_counter}")
                        self.resample_neurons(deads, torch.cat([x_a, x_b], dim=1), losses)
                        self.steps_since_active[deads] = 0

                for key in epoch_losses.keys():
                    epoch_losses[key].append(losses[key].item())

            for key in history.keys():
                history[key].append(np.mean(epoch_losses[key]))

            # Update tqdm bar with metrics
            pbar.set_postfix({
                "Total Loss": f"{history['total_loss'][-1]:.4f}",
                "L2 Loss": f"{history['recon_loss'][-1]:.4f}",
                "L0 Loss": f"{losses['l0_loss'].item():.4f}",
                "Expl Var A": f"{losses['explained_variance_a'].mean().item():.4f}",
                "Expl Var B": f"{losses['explained_variance_b'].mean().item():.4f}"
            })

        return history
