"""Step 5: Cross-Entropy Method planning in latent space toward a goal latent.

CEM searches in the model's *normalised* action space u = (a - a_mean) / a_std, so one sampling std
means the same thing for every joint and every checkpoint. Samples are clipped to
a_mean +/- bound * a_std (the model's own action statistics), intersected with optional raw bounds.
Planning is warm-started at the current action (repeated over the horizon) when one is given.

`cem_plan_batch` plans for many (start, goal) pairs at once (one CEM per pair, batched on the device);
`cem_plan` is the single-pair wrapper with the original signature.
"""
from __future__ import annotations

import torch

from .predictor import LatentPredictor

# Chosen on POOL episodes held out from 16- and 64-episode scratch models, never on TEST (see plan_eval.py).
CEM_DEFAULTS = dict(samples=256, elites=32, iters=6, init_std=0.5, bound=3.0, smooth=0.5, momentum=0.0, knots=2)


def _final_latent_n(model: LatentPredictor, zn0: torch.Tensor, un: torch.Tensor) -> torch.Tensor:
    """zn0 [N, D], un [N, H, A] (both model-normalised) -> normalised latent after H steps [N, D]."""
    z = zn0
    for t in range(un.shape[1]):
        z = model.step_n(z, un[:, t])
    return z


@torch.no_grad()
def plan_cost(model: LatentPredictor, z0: torch.Tensor, z_goal: torch.Tensor, actions: torch.Tensor,
              space: str = "raw") -> torch.Tensor:
    """Model-predicted L1 distance to the goal after executing raw `actions` [P, H, A] from raw z0 [P, D].

    space='raw': mean |z_H - z_goal| in raw latent units (comparable across checkpoints, as in evaluate.py);
    space='norm': the same in the model's normalised latent units (what CEM minimises).
    """
    zn0 = (z0 - model.z_mean) / model.z_std
    zg = (z_goal - model.z_mean) / model.z_std
    un = (actions - model.a_mean) / model.a_std
    d = (_final_latent_n(model, zn0, un) - zg).abs()
    if space == "raw":
        d = d * model.z_std
    return d.mean(-1)


def knot_matrix(horizon: int, knots: int) -> torch.Tensor:
    """W [H, K+1]: step k's action = W[k] @ [u_init, c_1..c_K], piecewise linear in time from the
    current action (time 0) through K evenly spaced control points (the last one at time H)."""
    K = max(1, min(knots, horizon))
    tk = torch.arange(K + 1, dtype=torch.float32) * horizon / K  # knot times 0..H
    W = torch.zeros(horizon, K + 1)
    for k in range(horizon):
        t = k + 1.0
        j = min(int(torch.searchsorted(tk, torch.tensor(t)).item()), K)
        j = max(j, 1)
        w = (t - tk[j - 1]) / (tk[j] - tk[j - 1])
        W[k, j - 1], W[k, j] = 1 - w, w
    return W


def _bounds(model: LatentPredictor, dev, bound: float, a_low, a_high) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised action box: a_mean +/- bound * a_std, intersected with the optional raw bounds."""
    A = model.a_mean.shape[0]
    a_mean, a_std = model.a_mean.to(dev), model.a_std.to(dev)
    lo = torch.full((A,), -float(bound), device=dev)
    hi = torch.full((A,), float(bound), device=dev)
    if a_low is not None:
        lo = torch.maximum(lo, (a_low.to(dev) - a_mean) / a_std)
    if a_high is not None:
        hi = torch.minimum(hi, (a_high.to(dev) - a_mean) / a_std)
    return lo, hi


@torch.no_grad()
def cem_plan_batch(model: LatentPredictor, z0: torch.Tensor, z_goal: torch.Tensor, horizon: int,
                   a_init: torch.Tensor | None = None, samples: int = 256, elites: int = 32, iters: int = 6,
                   init_std: float = 0.5, bound: float = 3.0, smooth: float = 0.0, momentum: float = 0.0,
                   knots: int = 0, a_low: torch.Tensor | None = None, a_high: torch.Tensor | None = None,
                   generator: torch.Generator | None = None, max_batch: int = 32768) -> torch.Tensor:
    """Plan raw action sequences [P, horizon, A] that drive z0 [P, D] to z_goal [P, D] after `horizon` steps.

    One independent CEM per pair, batched. All search happens in the model's normalised action space.
    a_init [P, A] or [A] (raw): warm start, the current action; the plan starts as a_init held for the
        whole horizon (default: the model's action mean).
    knots: 0 (or >= horizon) = one free action per step (classic CEM); K = the plan is piecewise linear
        from a_init through K evenly spaced control points (K=1: a straight ramp to one final target),
        so CEM searches K*A numbers instead of horizon*A.
    init_std: initial sampling std, in units of the model's action std. bound: box half-width, same units.
    Cost = mean |z_H - z_goal| in the model's normalised latent space
           + smooth * mean_k |u_k - u_{k-1}| (u_{-1} = warm start): a prior toward staying put, so the
             model has to "pay" for every move with predicted progress toward the goal.
    The current mean is always one of the samples, so a good mean is not lost to sampling noise. Noise is drawn from `generator` on the CPU,
    so a given seed gives the same noise on every device. Returns the final sampling mean, in raw units.
    """
    dev = z0.device
    P, A, H = z0.shape[0], model.a_mean.shape[0], horizon
    K = knots if 0 < knots < H else H
    elites = min(elites, samples)
    a_mean, a_std = model.a_mean.to(dev), model.a_std.to(dev)
    lo, hi = _bounds(model, dev, bound, a_low, a_high)
    if a_init is None:
        u0 = torch.zeros(P, A, device=dev)
    else:
        u0 = ((a_init.to(dev).float() - a_mean) / a_std).expand(P, A)
    u0 = torch.max(torch.min(u0, hi), lo)
    W = knot_matrix(H, K).to(dev)  # [H, K+1]; identity on the control points when K == H
    mean = u0[:, None].expand(P, K, A).clone()
    std = torch.full((P, K, A), float(init_std), device=dev)
    zn0 = (z0.float() - model.z_mean) / model.z_std
    zg = (z_goal.float() - model.z_mean) / model.z_std
    chunk = max(1, max_batch // samples)

    def expand(C: torch.Tensor) -> torch.Tensor:  # control points [P, S, K, A] -> actions [P, S, H, A]
        full = torch.cat([u0[:, None, None].expand(-1, C.shape[1], 1, A), C], dim=2)
        return torch.einsum("hk,pska->psha", W, full)

    for _ in range(iters):
        C = mean[:, None] + std[:, None] * torch.randn(P, samples, K, A, generator=generator).to(dev)
        C[:, 0] = mean
        C = torch.max(torch.min(C, hi), lo)
        U = expand(C)
        cost = torch.empty(P, samples, device=dev)
        for i in range(0, P, chunk):
            j = min(P, i + chunk)
            n = (j - i) * samples
            zH = _final_latent_n(model, zn0[i:j, None].expand(-1, samples, -1).reshape(n, -1),
                                 U[i:j].reshape(n, H, A))
            cost[i:j] = (zH.view(j - i, samples, -1) - zg[i:j, None]).abs().mean(-1)
        if smooth > 0:
            prev = torch.cat([u0[:, None, None].expand(P, samples, 1, A), U[:, :, :-1]], dim=2)
            cost = cost + smooth * (U - prev).abs().mean((-1, -2))
        idx = cost.topk(elites, dim=1, largest=False).indices
        el = torch.gather(C, 1, idx[:, :, None, None].expand(-1, -1, K, A))
        mean = momentum * mean + (1 - momentum) * el.mean(1)
        std = momentum * std + (1 - momentum) * (el.std(1) + 1e-4)
    return expand(mean[:, None])[:, 0] * a_std + a_mean


@torch.no_grad()
def cem_plan(model: LatentPredictor, z0: torch.Tensor, z_goal: torch.Tensor, horizon: int = 8,
             samples: int = 512, elites: int = 64, iters: int = 6,
             a_low: torch.Tensor | None = None, a_high: torch.Tensor | None = None,
             init_std: float = 0.5, a_init: torch.Tensor | None = None, bound: float = 3.0,
             smooth: float = 0.0, knots: int = 0, generator: torch.Generator | None = None) -> torch.Tensor:
    """Return a raw action sequence [horizon, A] for one start/goal pair. Execute the first action, then replan (MPC).

    z0 [D] or [1, D]; z_goal [D] or [1, D]. a_init (raw [A], e.g. the current action) warm-starts the search;
    without it, sampling starts at the model's training action mean. init_std is in units of the model's
    action std; samples are clipped to a_mean +/- bound * a_std and to the optional raw a_low / a_high.
    The tuned settings used by plan_eval are planner.CEM_DEFAULTS (pass them as keywords).
    """
    z0 = z0.reshape(1, -1)
    z_goal = z_goal.reshape(1, -1).to(z0.device)
    a0 = None if a_init is None else a_init.reshape(1, -1)
    return cem_plan_batch(model, z0, z_goal, horizon, a_init=a0, samples=samples, elites=elites, iters=iters,
                          init_std=init_std, bound=bound, smooth=smooth, knots=knots, a_low=a_low, a_high=a_high,
                          generator=generator)[0]
