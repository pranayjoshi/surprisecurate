"""Action-conditioned latent predictor: z_{t+1} = z_t + f(z_t, a_t).

The model carries its own normalisation stats as buffers (fit on its training episodes only),
so `step` / `rollout` take and return raw latents and raw actions, while training runs in
normalised space via `step_n` / `rollout_n`.
"""
from __future__ import annotations

import torch
from torch import nn


class LatentPredictor(nn.Module):
    def __init__(self, z_dim: int, a_dim: int, hidden: int = 1024, layers: int = 3):
        super().__init__()
        self.cfg = {"z_dim": z_dim, "a_dim": a_dim, "hidden": hidden, "layers": layers}
        self.z_norm = nn.LayerNorm(z_dim)
        blocks, d = [], z_dim + a_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        blocks.append(nn.Linear(d, z_dim))
        self.net = nn.Sequential(*blocks)
        self.register_buffer("z_mean", torch.zeros(z_dim))
        self.register_buffer("z_std", torch.ones(z_dim))
        self.register_buffer("a_mean", torch.zeros(a_dim))
        self.register_buffer("a_std", torch.ones(a_dim))

    def set_norm(self, norm: dict[str, torch.Tensor]) -> None:
        for k in ("z_mean", "z_std", "a_mean", "a_std"):
            getattr(self, k).copy_(norm[k])

    # normalised space (training) -------------------------------------------------
    def step_n(self, zn: torch.Tensor, an: torch.Tensor) -> torch.Tensor:
        return zn + self.net(torch.cat([self.z_norm(zn), an], dim=-1))  # residual: predict the change

    def forward(self, zn: torch.Tensor, an: torch.Tensor) -> torch.Tensor:  # used by DDP
        return self.step_n(zn, an)

    def rollout_n(self, zn0: torch.Tensor, an: torch.Tensor) -> torch.Tensor:
        out, z = [], zn0
        for t in range(an.shape[1]):
            z = self.step_n(z, an[:, t])
            out.append(z)
        return torch.stack(out, dim=1)

    # raw space (scoring, evaluation, planning) -----------------------------------
    def step(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        zn = (z - self.z_mean) / self.z_std
        an = (a - self.a_mean) / self.a_std
        return self.step_n(zn, an) * self.z_std + self.z_mean

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z0 [B, D], actions [B, H, A] (raw) -> predicted raw latents [B, H, D]."""
        zn0 = (z0 - self.z_mean) / self.z_std
        an = (actions - self.a_mean) / self.a_std
        return self.rollout_n(zn0, an) * self.z_std + self.z_mean


def latent_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 in latent space, as in V-JEPA-style predictors."""
    return (pred - target).abs().mean()


def save_checkpoint(model: LatentPredictor, path, **extra) -> None:
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "config": dict(model.cfg), **extra}, path)


def load_checkpoint(path, device: str = "cpu") -> tuple[LatentPredictor, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck.get("config") or {"z_dim": ck["z_dim"], "a_dim": ck["a_dim"]}
    m = LatentPredictor(**cfg)
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    if unexpected or [k for k in missing if k not in ("z_mean", "z_std", "a_mean", "a_std")]:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return m.to(device).eval(), ck
