"""Networks: an MLP for the regression baselines and a conditional 1D U-Net
(Chi et al. 2023, "Diffusion Policy", Sec. 3.2) for the diffusion policy.

Shapes used throughout:
    obs     (B, To, 18)  normalized observation history
    actions (B, Tp, 2)   normalized action chunk
"""

import math

import torch
from torch import nn


class MLP(nn.Module):
    """obs history (flattened) -> action chunk. Trained with MSE.

    repeat_current=True feeds the newest observation To times instead of the
    real history: same input size and parameter count, no extra information.
    It is the control for the observation-history ablation."""

    def __init__(self, obs_dim: int, obs_horizon: int, pred_horizon: int, hidden: int = 256, depth: int = 3,
                 repeat_current: bool = False):
        super().__init__()
        self.pred_horizon = pred_horizon
        self.repeat_current = repeat_current
        layers, d = [], obs_dim * obs_horizon
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, pred_horizon * 2))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.repeat_current:
            obs = obs[:, -1:].expand(-1, obs.shape[1], -1)
        return self.net(obs.flatten(1)).view(-1, self.pred_horizon, 2)


class SinusoidalEmbedding(nn.Module):
    """Diffusion timestep k -> vector, same idea as transformer positional encodings."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(-math.log(10_000) * torch.arange(half, device=k.device) / (half - 1))
        angle = k.float()[:, None] * freq[None]
        return torch.cat([angle.sin(), angle.cos()], dim=-1)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 5, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2),
            nn.GroupNorm(groups, c_out),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class FiLMResBlock(nn.Module):
    """Two conv blocks with a residual connection. The conditioning vector
    (observation + timestep) produces a per-channel scale and bias (FiLM) that
    modulates the features between the two convolutions."""

    def __init__(self, c_in: int, c_out: int, cond_dim: int, kernel: int = 5):
        super().__init__()
        self.conv1 = ConvBlock(c_in, c_out, kernel)
        self.conv2 = ConvBlock(c_out, c_out, kernel)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(x)
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = scale * h + bias
        return self.conv2(h) + self.skip(x)


class ConditionalUnet1D(nn.Module):
    """Predicts the noise in a noisy action chunk, given observations and the
    diffusion timestep. Convolutions run over the time axis of the chunk, so
    the network is biased toward smooth, temporally consistent actions."""

    def __init__(
        self,
        obs_dim: int,
        obs_horizon: int,
        action_dim: int = 2,
        down_dims: tuple[int, ...] = (128, 256, 512),
        time_dim: int = 128,
        kernel: int = 5,
    ):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.Mish(),
            nn.Linear(time_dim * 4, time_dim),
        )
        cond_dim = time_dim + obs_dim * obs_horizon

        dims = [action_dim, *down_dims]
        pairs = list(zip(dims[:-1], dims[1:]))
        self.down = nn.ModuleList()
        for i, (c_in, c_out) in enumerate(pairs):
            last = i == len(pairs) - 1
            self.down.append(nn.ModuleList([
                FiLMResBlock(c_in, c_out, cond_dim, kernel),
                FiLMResBlock(c_out, c_out, cond_dim, kernel),
                nn.Conv1d(c_out, c_out, 3, stride=2, padding=1) if not last else nn.Identity(),
            ]))
        mid = down_dims[-1]
        self.mid = nn.ModuleList([FiLMResBlock(mid, mid, cond_dim, kernel), FiLMResBlock(mid, mid, cond_dim, kernel)])
        self.up = nn.ModuleList()
        # Every up level doubles the length again, undoing the len(pairs)-1 downsamples.
        for c_in, c_out in reversed(pairs[1:]):
            self.up.append(nn.ModuleList([
                FiLMResBlock(c_out * 2, c_in, cond_dim, kernel),
                FiLMResBlock(c_in, c_in, cond_dim, kernel),
                nn.ConvTranspose1d(c_in, c_in, 4, stride=2, padding=1),
            ]))
        self.final = nn.Sequential(ConvBlock(down_dims[0], down_dims[0], kernel), nn.Conv1d(down_dims[0], action_dim, 1))

    def forward(self, noisy_actions: torch.Tensor, k: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        cond = torch.cat([self.time_emb(k), obs.flatten(1)], dim=-1)
        x = noisy_actions.transpose(1, 2)  # (B, 2, Tp): channels first for Conv1d
        skips = []
        for res1, res2, down in self.down:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = down(x)
        for res in self.mid:
            x = res(x, cond)
        for res1, res2, up in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = up(res2(res1(x, cond), cond))
        return self.final(x).transpose(1, 2)
