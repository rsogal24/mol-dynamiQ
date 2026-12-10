"""Device selection shared by candidate-model demos and training."""
import torch


def create_device():
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
