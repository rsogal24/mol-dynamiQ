import random
import os
import json
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
from collections import namedtuple, deque
import random
device  = torch.device(
    "cuda" if torch.cuda.is_available() else 
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

class DQN(nn.Module):
    def __init__(self,n_observations,n_actions,hidden_size=128):
        super(DQN,self).__init__()
        self.layer1 = torch.nn.Linear(n_observations,hidden_size)
        self.layer2 = torch.nn.Linear(hidden_size,hidden_size)
        self.layer3 = torch.nn.Linear(hidden_size,n_actions)

    def forward(self,x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)

Transition = namedtuple('Transition',
                        ('state', 'action', 'reward', 'next_state', 'done'))


class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
