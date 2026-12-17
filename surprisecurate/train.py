"""Train a latent predictor on a subset of POOL episodes. Single process (cpu/mps/cuda) or torchrun (DDP).

Training budget is a fixed number of optimiser steps (`steps`), so every subset gets the same compute;
`epochs` is accepted as a shorthand (steps = epochs * batches per epoch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .data import WindowBank, assert_no_test, fit_norm, load_cache, load_or_make_split, pick_device
from .predictor import LatentPredictor, latent_loss, save_checkpoint


def train_predictor(episodes: list[dict], steps: int | None = None, epochs: int | None = None,
                    horizon: int = 4, lr: float = 3e-4, batch_size: int = 256, hidden: int = 1024,
                    layers: int = 3, z_norm: str = "dim", weight_decay: float = 0.01,
                    val_frac: float = 0.0, eval_every: int = 50, patience: int = 4,
                    device: str = "cpu", ddp: bool = False, seed: int = 0, log: bool = True) -> LatentPredictor:
    """Returns the trained model (on `device`, eval mode).

    `model.train_ids` lists every episode it saw (fit + validation). With val_frac > 0, a seeded
    val_frac of the given episodes (at least 1) is held out *from this training set* for early
    stopping: the weights with the best validation rollout loss are returned, and training stops after
    `patience` evaluations without improvement. `model.train_log` records the curve.
    """
    if not episodes:
        raise ValueError("no training episodes")
    torch.manual_seed(seed)
    all_ids = [e["id"] for e in episodes]
    val_eps: list[dict] = []
    if val_frac > 0 and len(episodes) >= 4:
        order = sorted(all_ids)
        random.Random(f"val-{seed}").shuffle(order)
        val_set = set(order[:max(1, round(val_frac * len(episodes)))])
        val_eps = [e for e in episodes if e["id"] in val_set]
        episodes = [e for e in episodes if e["id"] not in val_set]
    z_dim, a_dim = episodes[0]["z"].shape[1], episodes[0]["a"].shape[1]
    norm = fit_norm(episodes, z_norm)
    model = LatentPredictor(z_dim, a_dim, hidden, layers)
    model.set_norm(norm)
    model.to(device)

    bank = WindowBank(episodes, horizon, norm, device)
    val_bank = WindowBank(val_eps, horizon, norm, device) if val_eps else None
    if val_bank is not None and len(val_bank) == 0:
        val_bank = None
    if len(bank) == 0:
        raise ValueError(f"no finite training windows of horizon {horizon}")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    per_rank = max(1, len(bank) // world)
    batches_per_epoch = max(1, math.ceil(per_rank / batch_size))
    if steps is None:
        steps = (epochs if epochs is not None else 20) * batches_per_epoch

    net = (torch.nn.parallel.DistributedDataParallel(model, device_ids=[device] if device.startswith("cuda") else None)
           if ddp else model)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    g = torch.Generator().manual_seed(seed)  # identical permutation on every rank; each rank takes its shard

    model.train()
    order, pos, t0, run_loss, run_n = None, 0, time.time(), 0.0, 0
    log_every = max(1, steps // 5)
    best, best_step, best_state, bad_evals, curve = math.inf, 0, None, 0, []
    stopped = steps
    for step in range(steps):
        if val_bank is not None and step > 0 and step % eval_every == 0:
            v = _val_loss(model, val_bank)
            curve.append((step, v))
            if v < best - 1e-6:
                best, best_step, bad_evals = v, step, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad_evals += 1
                if bad_evals >= patience:
                    stopped = step
                    break
            model.train()
        if order is None or pos + batch_size > len(order):
            perm = torch.randperm(len(bank), generator=g)[rank::world][:per_rank]
            order, pos = perm.to(device), 0
        idx = order[pos:pos + batch_size]
        pos += batch_size
        z0, acts, target = bank.batch(idx)
        pred = _rollout(net, z0, acts)
        loss = latent_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if log and (step % log_every == 0 or step == steps - 1):
            run_loss = loss.item()
            run_n = (step + 1) * len(idx)
            print(f"  step {step:5d}/{steps}  loss {run_loss:.4f}  {run_n / (time.time() - t0):.0f} samples/s",
                  flush=True)
    if val_bank is not None and stopped == steps:  # final evaluation at the end of the budget
        v = _val_loss(model, val_bank)
        curve.append((steps, v))
        if v < best - 1e-6:
            best, best_step, best_state = v, steps, None  # current weights are best
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.train_ids = all_ids
    model.train_log = {"steps_budget": steps, "steps_run": stopped, "best_step": best_step if val_bank else stopped,
                       "best_val_loss": best if val_bank else None, "val_curve": curve,
                       "n_fit_episodes": len(episodes), "val_ids": [e["id"] for e in val_eps] if val_bank else []}
    if log and val_bank is not None:
        print(f"  early stopping: best val {best:.4f} at step {best_step} (ran {stopped}/{steps})", flush=True)
    return model


@torch.no_grad()
def _val_loss(model: LatentPredictor, bank: WindowBank, chunk: int = 4096) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(bank), chunk):
        idx = torch.arange(i, min(i + chunk, len(bank)), device=bank.starts.device)
        z0, acts, target = bank.batch(idx)
        tot += (model.rollout_n(z0, acts) - target).abs().mean(dim=(1, 2)).sum().item()
        n += len(idx)
    return tot / max(n, 1)


def _rollout(net, z0, acts):
    # Calling forward (= step_n) through the DDP wrapper keeps gradient sync correct.
    out, z = [], z0
    for t in range(acts.shape[1]):
        z = net(z, acts[:, t])
        out.append(z)
    return torch.stack(out, dim=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", type=Path, default=Path("results/split.json"),
                   help="created (seeded) if missing; TEST episodes are never trained on")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--subsets", type=Path, default=None,
                   help="json with {name: [ids]} (e.g. from surprise.py --select)")
    p.add_argument("--subset", default="full", help="'full' = the whole POOL")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--z-norm", default="dim", choices=["dim", "global", "none"])
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="fraction of the training episodes held out for early stopping (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    ddp = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        device = f"cuda:{int(os.environ['LOCAL_RANK'])}" if torch.cuda.is_available() else "cpu"
        if device != "cpu":
            torch.cuda.set_device(device)
    else:
        rank, device = 0, pick_device(args.device)

    split = load_or_make_split(args.split, args.cache, args.test_frac, args.split_seed) if rank == 0 else None
    if ddp:
        dist.barrier()
        split = json.loads(Path(args.split).read_text())
    ids = list(split["pool"])
    if args.subsets and args.subset != "full":
        ids = list(json.loads(args.subsets.read_text())[args.subset])
    assert_no_test(ids, split, f"subset {args.subset}")
    episodes = load_cache(args.cache, ids)
    model = train_predictor(episodes, args.steps, args.epochs, args.horizon, batch_size=args.batch_size,
                            hidden=args.hidden, z_norm=args.z_norm, val_frac=args.val_frac, device=device,
                            ddp=ddp, seed=args.seed, log=rank == 0)
    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model, args.out, subset=args.subset, n_episodes=len(episodes),
                        train_ids=model.train_ids, seed=args.seed)
        print(f"saved {args.out} ({len(episodes)} episodes)")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
