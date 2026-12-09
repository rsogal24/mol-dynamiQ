import random
import os
import sys
import json
import torch
from torch import nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#import necesssary functions from landscapes.py
from environments.landscapes_2d.env_1.landscapes import (double_well_gradient, 
                                                         double_well_energy)
#import necessary functions from dynamics.py
from environments.landscapes_2d.env_1.dynamics import (position_to_cell, 
                                                       count_visits, reflect_position, 
                                                       gen_traj, plot_trajectory, plot_visit_heatmap)
# Use the same grid settings as the simulation and archive.
from environments.landscapes_2d.env_1.dynamics import (LOWER_BOUND, 
                                                       UPPER_BOUND, GRID_SIZE)

def create_device():
    device  = torch.device(
        "cuda" if torch.cuda.is_available() else 
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )
    return device

def build_observation_vector(device, budget_fraction, visit_counts, visit_pos):
    occupied_mask = (visit_counts > 0).astype(np.float32).flatten()
    counts_flat = visit_counts.flatten()
    positions_flat = visit_pos.flatten()
    observation = torch.cat([
    torch.as_tensor(
        np.log1p(counts_flat) / np.log1p(100001),
        dtype=torch.float32, device=device,
    ),
    torch.as_tensor(occupied_mask, dtype=torch.float32, device=device),
    torch.as_tensor(positions_flat / 2.0, dtype=torch.float32, device=device),
    torch.tensor([budget_fraction], dtype=torch.float32, device=device),
])

    observation.unsqueeze_(0)  # Add batch dimension
    return observation
