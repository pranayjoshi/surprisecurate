"""Step 5: Cross-Entropy Method planning in latent space toward a goal latent (not used in offline v1)."""
from __future__ import annotations

import torch

from .predictor import LatentPredictor


@torch.no_grad()
def cem_plan(model: LatentPredictor, z0: torch.Tensor, z_goal: torch.Tensor, horizon: int = 8,
             samples: int = 512, elites: int = 64, iters: int = 6,
             a_low: torch.Tensor | None = None, a_high: torch.Tensor | None = None,
             init_std: float = 0.5) -> torch.Tensor:
    """Return a raw action sequence [horizon, A]. Execute the first action, then replan (MPC).

    Sampling starts at the model's training action mean with std = init_std * action std.
    """
    a_dim = model.a_mean.shape[0]
    dev = z0.device
    mean = model.a_mean.to(dev).expand(horizon, a_dim).clone()
    std = (init_std * model.a_std.to(dev)).expand(horizon, a_dim).clone()
    for _ in range(iters):
        acts = mean + std * torch.randn(samples, horizon, a_dim, device=dev)
        if a_low is not None:
            acts = torch.max(torch.min(acts, a_high), a_low)
        traj = model.rollout(z0.expand(samples, -1), acts)
        cost = (traj[:, -1] - z_goal).abs().mean(-1)  # distance to goal at end of horizon
        elite = acts[cost.topk(elites, largest=False).indices]
        mean, std = elite.mean(0), elite.std(0) + 1e-4
    return mean
