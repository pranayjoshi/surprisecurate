"""Cached latents, the fixed train/test split, normalisation stats and the training window bank.

Cache contract (one file per episode, written by features.py):
    cache/ep_{i:05d}.pt = {"z": float16 [T, D], "a": float32 [T, A], "meta": dict, "thumbs": uint8 [6,128,128,3]}
plus cache/manifest.json. Everything loads with torch.load(..., weights_only=True).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

EPS = 1e-6


# ----------------------------------------------------------------------------- device

def pick_device(pref: str = "auto") -> str:
    """'auto' -> cuda, then mps, then cpu. Anything else is returned as given."""
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------- cache

def episode_ids(cache: Path) -> list[str]:
    ids = sorted(f.stem for f in Path(cache).glob("ep_*.pt"))
    if not ids:
        raise FileNotFoundError(f"no ep_*.pt files in {cache}")
    return ids


def load_episode(path: Path, with_thumbs: bool = False) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=True)
    ep = {"id": Path(path).stem, "z": d["z"], "a": d["a"].float(), "meta": d.get("meta", {})}
    if with_thumbs and "thumbs" in d:
        ep["thumbs"] = d["thumbs"]
    return ep


def load_cache(cache: Path, ids: list[str] | None = None, with_thumbs: bool = False) -> list[dict]:
    """Load episodes (all, or only `ids`, in that order). z stays float16 to save memory."""
    ids = episode_ids(cache) if ids is None else list(ids)
    return [load_episode(Path(cache) / f"{i}.pt", with_thumbs) for i in ids]


def load_thumbs(cache: Path, ids: list[str]) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    """({id: uint8 [K,H,W,3]} for episodes that have thumbs, {id: meta})."""
    thumbs, metas = {}, {}
    for i in ids:
        d = torch.load(Path(cache) / f"{i}.pt", map_location="cpu", weights_only=True)
        metas[i] = d.get("meta", {})
        if "thumbs" in d:
            thumbs[i] = d["thumbs"]
    return thumbs, metas


# ----------------------------------------------------------------------------- split

def make_split(ids: list[str], test_frac: float = 0.2, seed: int = 0) -> dict:
    """Fixed, seeded episode-level split. TEST is never scored, selected from or trained on."""
    ids = sorted(ids)
    if len(ids) < 2:
        raise ValueError("need at least 2 episodes to split")
    shuffled = ids[:]
    random.Random(f"split-{seed}").shuffle(shuffled)
    n_test = min(len(ids) - 1, max(1, round(test_frac * len(ids))))
    test = sorted(shuffled[:n_test])
    pool = sorted(shuffled[n_test:])
    return {"seed": seed, "test_frac": test_frac, "n_total": len(ids), "test": test, "pool": pool}


def write_split(split: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(split, indent=1))


def read_split(path: Path, cache: Path | None = None) -> dict:
    split = json.loads(Path(path).read_text())
    assert not set(split["test"]) & set(split["pool"]), "split.json: test and pool overlap"
    if cache is not None:
        have = set(episode_ids(cache))
        listed = set(split["test"]) | set(split["pool"])
        if listed != have:
            raise ValueError(f"{path} does not match {cache}: {len(listed - have)} listed episodes missing, "
                             f"{len(have - listed)} cached episodes not in the split. Use a new split file.")
    return split


def load_or_make_split(path: Path, cache: Path, test_frac: float = 0.2, seed: int = 0) -> dict:
    path = Path(path)
    if path.exists():
        split = read_split(path, cache)
        if split["seed"] != seed or abs(split["test_frac"] - test_frac) > 1e-9:
            print(f"note: using existing {path} (seed={split['seed']}, test_frac={split['test_frac']})")
        return split
    split = make_split(episode_ids(cache), test_frac, seed)
    write_split(split, path)
    print(f"wrote {path}: {len(split['pool'])} pool / {len(split['test'])} test episodes")
    return split


def assert_no_test(ids, split: dict, what: str) -> None:
    leak = set(ids) & set(split["test"])
    if leak:
        raise AssertionError(f"{what} contains {len(leak)} TEST episodes, e.g. {sorted(leak)[:3]}")


# ----------------------------------------------------------------------------- normalisation

def fit_norm(episodes: list[dict], z_mode: str = "dim") -> dict[str, torch.Tensor]:
    """Mean/std of actions (per dim) and latents ('dim', 'global' or 'none'), finite values only.

    Fit on the training episodes of one model only, then stored in its checkpoint.
    """
    a = torch.cat([e["a"].float() for e in episodes])
    z = torch.cat([e["z"].float() for e in episodes])
    a_mean, a_std = _finite_mean_std(a)
    if z_mode == "none":
        z_mean, z_std = torch.zeros(z.shape[1]), torch.ones(z.shape[1])
    else:
        z_mean, z_std = _finite_mean_std(z)
        if z_mode == "global":
            z_std = torch.full_like(z_std, z_std.pow(2).mean().sqrt().item())
        elif z_mode != "dim":
            raise ValueError(f"z_mode must be dim|global|none, got {z_mode}")
    # floor tiny stds (constant dims) so normalisation never explodes
    a_std = torch.clamp(a_std, min=max(EPS, 1e-3 * a_std.mean().item()))
    z_std = torch.clamp(z_std, min=max(EPS, 1e-3 * z_std.mean().item()))
    return {"z_mean": z_mean, "z_std": z_std, "a_mean": a_mean, "a_std": a_std}


def _finite_mean_std(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ok = torch.isfinite(x)
    cnt = ok.sum(0).clamp(min=1)
    x0 = torch.where(ok, x, torch.zeros_like(x))
    mean = x0.sum(0) / cnt
    var = (torch.where(ok, x - mean, torch.zeros_like(x)) ** 2).sum(0) / cnt
    return mean, var.sqrt()


# ----------------------------------------------------------------------------- windows

class WindowBank:
    """All training windows (z_t, a_{t..t+H-1}, z_{t+1..t+H}) as flat tensors on one device.

    Windows with any non-finite value are skipped, so a corrupt episode cannot poison training.
    Batches are built by index arithmetic: much faster than a per-item Dataset on CPU and MPS.
    """

    def __init__(self, episodes: list[dict], horizon: int, norm: dict[str, torch.Tensor], device: str = "cpu"):
        self.h = horizon
        zs, as_, starts, off = [], [], [], 0
        for ep in episodes:
            z = (ep["z"].float() - norm["z_mean"]) / norm["z_std"]
            a = (ep["a"].float() - norm["a_mean"]) / norm["a_std"]
            T = len(z)
            if T > horizon:
                bad = ~(torch.isfinite(z).all(1) & torch.isfinite(a).all(1))
                # window starting at t uses z[t..t+H] and a[t..t+H-1]
                bad_c = torch.cat([torch.zeros(1), torch.cumsum(bad.float(), 0)])
                t = torch.arange(T - horizon)
                ok = (bad_c[t + horizon + 1] - bad_c[t]) == 0
                starts.append(t[ok] + off)
            zs.append(torch.nan_to_num(z, 0.0, 0.0, 0.0))
            as_.append(torch.nan_to_num(a, 0.0, 0.0, 0.0))
            off += T
        self.z = torch.cat(zs).to(device)
        self.a = torch.cat(as_).to(device)
        self.starts = torch.cat(starts).to(device) if starts else torch.zeros(0, dtype=torch.long, device=device)
        self.ar = torch.arange(horizon, device=device)

    def __len__(self) -> int:
        return len(self.starts)

    def batch(self, idx: torch.Tensor):
        s = self.starts[idx]
        return self.z[s], self.a[s[:, None] + self.ar], self.z[s[:, None] + 1 + self.ar]
