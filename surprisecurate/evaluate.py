"""Step 6: offline evals on the held-out TEST split only.

Rollout L1 vs horizon (every start position of every test episode) and one-step L1 (every transition).
Errors are in raw latent units, so models with different normalisation stats are comparable; an extra
"poolnorm" variant divides each latent dim by its POOL std (same reference for every model).
Real-robot planning success is logged by hand (results/planning_trials.csv) and joined here.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from .data import assert_no_test, fit_norm, load_cache, pick_device, read_split
from .predictor import LatentPredictor, load_checkpoint


@torch.no_grad()
def evaluate_model(model: LatentPredictor, episodes: list[dict], horizon: int = 16,
                   z_scale: torch.Tensor | None = None) -> dict:
    dev = next(model.parameters()).device
    H = horizon
    sum_h = torch.zeros(H, dtype=torch.float64)
    sum_hn = torch.zeros(H, dtype=torch.float64)
    n_win, n_skip, os_sum, os_n = 0, 0, 0.0, 0
    inv = (1.0 / z_scale.to(dev)) if z_scale is not None else None
    for ep in episodes:
        z, a = ep["z"].float().to(dev), ep["a"].float().to(dev)
        T = len(z)
        bad = ~(torch.isfinite(z).all(1) & torch.isfinite(a).all(1))
        # one-step error over all finite transitions
        if T >= 2:
            ok1 = ~(bad[:-1] | bad[1:])
            if ok1.any():
                e1 = (model.step(z[:-1][ok1], a[:-1][ok1]) - z[1:][ok1]).abs().mean(-1)
                os_sum += e1.sum().item()
                os_n += int(ok1.sum())
        if T <= H:
            continue
        bc = torch.cat([torch.zeros(1, device=dev), torch.cumsum(bad.float(), 0)])
        t = torch.arange(T - H, device=dev)
        ok = (bc[t + H + 1] - bc[t]) == 0
        n_skip += int((~ok).sum())
        starts = t[ok]
        if len(starts) == 0:
            continue
        ar = torch.arange(H, device=dev)
        pred = model.rollout(z[starts], a[starts[:, None] + ar])
        diff = (pred - z[starts[:, None] + 1 + ar]).abs()
        sum_h += diff.mean(-1).sum(0).cpu().double()
        if inv is not None:
            sum_hn += (diff * inv).mean(-1).sum(0).cpu().double()
        n_win += len(starts)
    out = {"rollout_l1": (sum_h / max(n_win, 1)).tolist(), "one_step_l1": os_sum / max(os_n, 1),
           "n_windows": n_win, "n_windows_skipped_nonfinite": n_skip, "n_transitions": os_n,
           "n_episodes": len(episodes)}
    if inv is not None:
        out["rollout_l1_poolnorm"] = (sum_hn / max(n_win, 1)).tolist()
    return out


class CopyLast(torch.nn.Module):
    """Reference 'predictor' that ignores actions: z_{t+k} = z_t. A trained model should beat it."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def step(self, z, a):
        return z

    def rollout(self, z0, actions):
        return z0[:, None].expand(-1, actions.shape[1], -1)


def rollout_error(model: LatentPredictor, episodes: list[dict], horizon: int = 16) -> list[float]:
    return evaluate_model(model, episodes, horizon)["rollout_l1"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", type=Path, default=Path("results/split.json"),
                   help="only its TEST episodes are evaluated")
    p.add_argument("--ckpts", type=Path, nargs="+", required=True)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--trials", type=Path, default=Path("results/planning_trials.csv"),
                   help="csv: subset,task,success(0/1)")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    split = read_split(args.split, args.cache)
    device = pick_device(args.device)
    test = load_cache(args.cache, split["test"])
    z_scale = fit_norm(load_cache(args.cache, split["pool"]), "dim")["z_std"]
    success: dict[str, list[int]] = {}
    if args.trials.exists():
        for row in csv.DictReader(args.trials.open()):
            success.setdefault(row["subset"], []).append(int(row["success"]))

    report = {}
    for path in args.ckpts:
        model, ck = load_checkpoint(path, device)
        if "train_ids" in ck:
            assert_no_test(ck["train_ids"], split, f"checkpoint {path}")
        else:
            print(f"warning: {path} has no train_ids; cannot verify it never saw TEST episodes")
        res = evaluate_model(model, test, args.horizon, z_scale)
        name = ck.get("subset", Path(path).stem)
        trials = success.get(name, [])
        res.update({"n_train_episodes": ck.get("n_episodes"), "planning_trials": len(trials),
                    "planning_success": sum(trials) / len(trials) if trials else None})
        report[str(path)] = {"subset": name, **res}
        e = res["rollout_l1"]
        print(f"{name:>13}: eps={ck.get('n_episodes')}  err@1={e[0]:.4f}  err@{args.horizon}={e[-1]:.4f}"
              f"  success={res['planning_success']}")
    (args.out / "eval_ckpts.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
