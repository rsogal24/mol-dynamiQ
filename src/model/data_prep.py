import numpy as np
import torch

def create_device():
    device  = torch.device(
        "cuda" if torch.cuda.is_available() else 
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    return device

def build_observation_vector(device, budget_fraction, visit_counts, visit_pos):
    occupied_mask = (visit_counts > 0).flatten()
    counts_flat = visit_counts.flatten()
    positions_flat = visit_pos.flatten()
    observation = np.concatenate([
        np.log1p(counts_flat) / np.log1p(100001),
        occupied_mask,
        positions_flat / 2.0,
        [budget_fraction],
    ])
    return torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
