"""DDPM noise schedule, training loss, and samplers (DDPM and DDIM).

Notation (Ho et al. 2020):
    a_0        clean action chunk (normalized to roughly [-1, 1])
    k          diffusion step, 0 = clean ... K-1 = (almost) pure noise
    abar_k     prod_{i<=k} (1 - beta_i): how much signal survives at step k
    a_k        sqrt(abar_k) a_0 + sqrt(1 - abar_k) eps,  eps ~ N(0, I)

The network eps_theta(a_k, k, obs) is trained to predict eps with MSE. At
inference we start from pure noise and repeatedly remove the predicted noise.
"""

import math

import torch
from torch import nn


def cosine_betas(K: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Nichol & Dhariwal 2021 cosine schedule ("squaredcos_cap_v2" in diffusers).
    Destroys signal more gradually than a linear schedule, which matters when
    K is small (100 here)."""
    f = lambda t: math.cos((t / K + s) / (1 + s) * math.pi / 2) ** 2  # noqa: E731
    return torch.tensor([min(1 - f(i + 1) / f(i), max_beta) for i in range(K)], dtype=torch.float32)


class NoiseSchedule(nn.Module):
    def __init__(self, K: int = 100):
        super().__init__()
        self.K = K
        beta = cosine_betas(K)
        alpha = 1 - beta
        abar = torch.cumprod(alpha, 0)
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("abar", abar)

    def add_noise(self, a0, k, eps):
        ab = self.abar[k].view(-1, *([1] * (a0.dim() - 1)))
        return ab.sqrt() * a0 + (1 - ab).sqrt() * eps

    def loss(self, model, a0, obs):
        """Standard epsilon-prediction loss for one batch."""
        k = torch.randint(0, self.K, (len(a0),), device=a0.device)
        eps = torch.randn_like(a0)
        return nn.functional.mse_loss(model(self.add_noise(a0, k, eps), k, obs), eps)

    @torch.no_grad()
    def sample(self, model, obs, shape, steps: int | None = None, sampler: str = "ddim",
               generator: torch.Generator | None = None, clip: float = 1.0, return_trajectory: bool = False):
        """Generate action chunks for a batch of observations.

        sampler="ddpm": the original stochastic reverse process, uses all K steps.
        sampler="ddim": deterministic DDIM (Song et al. 2021, eta=0) on a
            subsequence of `steps` timesteps. Same trained model, fewer steps.
        At every step the implied clean sample a_0 is clipped to [-clip, clip],
        the range of the normalized training actions.
        """
        device = obs.device
        a = torch.randn(shape, device=device, generator=generator)
        traj = [a]
        if sampler == "ddpm":
            ks = list(range(self.K - 1, -1, -1))
        else:
            steps = steps or self.K
            ks = torch.linspace(self.K - 1, 0, steps).round().long().unique_consecutive().tolist()
        for j, k in enumerate(ks):
            kk = torch.full((shape[0],), k, device=device, dtype=torch.long)
            eps = model(a, kk, obs)
            ab = self.abar[k]
            a0 = ((a - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-clip, clip)
            if sampler == "ddpm":
                ab_prev = self.abar[k - 1] if k > 0 else torch.ones((), device=device)
                # Posterior q(a_{k-1} | a_k, a_0): Ho et al. eq. 7.
                mean = (ab_prev.sqrt() * self.beta[k] * a0 + self.alpha[k].sqrt() * (1 - ab_prev) * a) / (1 - ab)
                if k > 0:
                    var = self.beta[k] * (1 - ab_prev) / (1 - ab)
                    mean = mean + var.sqrt() * torch.randn(shape, device=device, generator=generator)
                a = mean
            else:
                ab_prev = self.abar[ks[j + 1]] if j + 1 < len(ks) else torch.ones((), device=device)
                eps = (a - ab.sqrt() * a0) / (1 - ab).sqrt()  # re-derive eps from the clipped a0
                a = ab_prev.sqrt() * a0 + (1 - ab_prev).sqrt() * eps
            traj.append(a)
        return (a, traj) if return_trajectory else a
