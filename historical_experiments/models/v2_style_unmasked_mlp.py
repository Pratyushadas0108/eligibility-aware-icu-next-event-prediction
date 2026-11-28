
import torch
from torch import nn

class V2StyleUnmaskedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(414),
            nn.Linear(414, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, 4),
        )

    def forward(self, features):
        assert features.ndim == 2
        assert features.shape[1] == 414
        return self.network(features)
