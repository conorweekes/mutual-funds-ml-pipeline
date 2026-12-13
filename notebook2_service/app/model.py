import torch
from torch import nn

ARCHITECTURE_ID = "fund-mlp-2xrelu-linear-v1"


class FundMLP(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        return self.network(x)


def audit_state_dict(state, hidden_size):
    expected = {
        "network.0.weight": (hidden_size, 3),
        "network.0.bias": (hidden_size,),
        "network.2.weight": (hidden_size, hidden_size),
        "network.2.bias": (hidden_size,),
        "network.4.weight": (1, hidden_size),
        "network.4.bias": (1,)
    }
    shapes = {name: tuple(t.shape) for name, t in state.items()}
    n_params = sum(t.numel() for t in state.values())
    n_nonfinite = sum((~torch.isfinite(t)).sum().item() for t in state.values())
    return {
        "ok": shapes == expected and n_nonfinite == 0,
        "n_params": n_params,
        "n_nonfinite": n_nonfinite
    }
