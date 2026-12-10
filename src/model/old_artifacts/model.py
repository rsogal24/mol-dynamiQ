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

    def sample(self, batch_size, terminal_count=None):
        if terminal_count is None:
            return random.sample(self.memory, batch_size)
        if type(terminal_count) is not int or not 0 <= terminal_count <= batch_size:
            raise ValueError("terminal_count must be an integer between zero and batch_size")
        terminal = [item for item in self.memory if item.done]
        nonterminal = [item for item in self.memory if not item.done]
        if len(terminal) < terminal_count or len(nonterminal) < batch_size - terminal_count:
            raise ValueError("Not enough distinct transitions for the requested replay balance")
        return (random.sample(terminal, terminal_count)
                + random.sample(nonterminal, batch_size - terminal_count))

    def __len__(self):
        return len(self.memory)
