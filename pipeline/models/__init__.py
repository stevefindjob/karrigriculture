"""CNN + MLP policy for behavior cloning / PPO warm start."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.features import GLOBAL_DIM, MACRO_INTENTS, N_BOARD_CH, UNIT_OPS

MAX_UNITS = 14


class MacroPolicyNet(nn.Module):
    def __init__(self, board_ch: int = N_BOARD_CH, global_dim: int = GLOBAL_DIM):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(board_ch, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.g_mlp = nn.Sequential(
            nn.Linear(global_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
        )
        fused = 64 + 128
        self.trunk = nn.Sequential(
            nn.Linear(fused, 256),
            nn.ReLU(inplace=True),
        )
        self.macro_head = nn.Linear(256, len(MACRO_INTENTS))
        self.unit_head = nn.Linear(256, MAX_UNITS * len(UNIT_OPS))
        self.value_head = nn.Linear(256, 1)

    def forward(self, board: torch.Tensor, global_vec: torch.Tensor):
        # board: (B, C, H, W)
        b = self.cnn(board).flatten(1)
        g = self.g_mlp(global_vec)
        h = self.trunk(torch.cat([b, g], dim=-1))
        macro_logits = self.macro_head(h)
        unit_logits = self.unit_head(h).view(-1, MAX_UNITS, len(UNIT_OPS))
        value = self.value_head(h).squeeze(-1)
        return macro_logits, unit_logits, value

    def bc_loss(
        self,
        board,
        global_vec,
        unit_actions,
        unit_mask,
        macro,
    ):
        macro_logits, unit_logits, _ = self.forward(board, global_vec)
        loss_m = F.cross_entropy(macro_logits, macro)
        # unit CE with mask
        B, U, A = unit_logits.shape
        flat_logits = unit_logits.reshape(B * U, A)
        flat_tgt = unit_actions.reshape(B * U)
        flat_loss = F.cross_entropy(flat_logits, flat_tgt, reduction="none").view(B, U)
        denom = unit_mask.sum().clamp_min(1.0)
        loss_u = (flat_loss * unit_mask).sum() / denom
        return loss_m + loss_u, {"macro": float(loss_m.detach()), "unit": float(loss_u.detach())}
