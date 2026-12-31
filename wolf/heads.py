"""Auxiliary final-outcome supervision for the joint PPO policies."""
import torch
from torch import nn
from torch.nn import functional as F


class WinHeads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.leader = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
        self.core = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, encoded):
        return torch.cat((self.leader(encoded), self.core(encoded)), dim=-1)
