import random
import os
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


device  = torch.device(
    "cuda" if torch.cuda.is_available() else 
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

trajectory = gen_traj(
    pos_1=0.0, pos_2=0.0, mobility=1.0, dt=0.001, temperature=0.2, n_steps=10000, seed=42
)

