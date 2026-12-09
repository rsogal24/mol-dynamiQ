from collections import namedtuple, deque
import random

import torch
from torch import nn

class DQN(nn.Module):
    def __init__(self,n_observations,n_actions,hidden_size=128):
        super().__init__()
        self.layer1 = torch.nn.Linear(n_observations,hidden_size)
        self.layer2 = torch.nn.Linear(hidden_size,hidden_size)
        self.layer3 = torch.nn.Linear(hidden_size,n_actions)

    def forward(self,x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)

Transition = namedtuple('Transition',
                        ('state', 'action', 'reward', 'next_state', 'done'))


class ReplayMemory:

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
