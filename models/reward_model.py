import torch
import torch.nn as nn

class RewardModel(nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.fc(x)