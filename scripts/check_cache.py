"""Sanity-check a latent cache written by surprisecurate.features.

    .venv/bin/python scripts/check_cache.py --cache cache/

Checks every ep_*.pt against the contract (weights_only load), prints shape stats, NaNs, how much
latents vary over time, and compares the distance between consecutive steps with the distance
between random step pairs (within an episode and across episodes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surprisecurate.features import validate_record  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--pairs", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    files = sorted(args.cache.glob("ep_*.pt"))
    if not files:
        raise SystemExit(f"no ep_*.pt in {args.cache}")
    g = torch.Generator().manual_seed(args.seed)
    Ts, Ds, As, bad = [], set(), set(), []
    cons, within, time_std = [], [], []
    pool = []  # (episode, z) for cross-episode pairs
    for f in files:
        rec = torch.load(f, weights_only=True)
        try:
            validate_record(rec)
        except ValueError as e:
            bad.append((f.name, str(e)))
            continue
        z = rec["z"].float()
        T, D = z.shape
        Ts.append(T); Ds.add(D); As.add(rec["a"].shape[1])
        if f.stem != f"ep_{rec['meta']['episode_index']:05d}":
            bad.append((f.name, "file name does not match meta.episode_index"))
        time_std.append(z.std(dim=0).mean().item())
        cons.append((z[1:] - z[:-1]).norm(dim=1).mean().item())
        i = torch.randint(0, T, (200,), generator=g)
        j = torch.randint(0, T, (200,), generator=g)
        keep = (i - j).abs() > 1
        within.append((z[i[keep]] - z[j[keep]]).norm(dim=1).mean().item())
        pool.append(z)

    e1 = torch.randint(0, len(pool), (args.pairs,), generator=g)
    e2 = torch.randint(0, len(pool), (args.pairs,), generator=g)
    cross = []
    for a, b in zip(e1.tolist(), e2.tolist()):
        if a == b:
            continue
        za, zb = pool[a], pool[b]
        ia = torch.randint(0, len(za), (1,), generator=g).item()
        ib = torch.randint(0, len(zb), (1,), generator=g).item()
        cross.append((za[ia] - zb[ib]).norm().item())

    manifest = json.loads((args.cache / "manifest.json").read_text()) if (args.cache / "manifest.json").exists() else {}
    out = {
        "n_files": len(files), "n_valid": len(Ts), "bad": bad,
        "T_min": int(min(Ts)), "T_median": float(np.median(Ts)), "T_max": int(max(Ts)), "T_total": int(sum(Ts)),
        "D": sorted(Ds), "A": sorted(As),
        "z_time_std_mean_over_eps": float(np.mean(time_std)), "z_time_std_min_ep": float(np.min(time_std)),
        "consecutive_dist_mean": float(np.mean(cons)),
        "random_within_ep_dist_mean": float(np.mean(within)),
        "random_cross_ep_dist_mean": float(np.mean(cross)),
        "ratio_consecutive_to_within": float(np.mean(cons) / np.mean(within)),
        "ratio_consecutive_to_cross": float(np.mean(cons) / np.mean(cross)),
        "manifest_n_episodes": manifest.get("n_episodes"),
        "encode_seconds_per_episode_mean": manifest.get("encode_seconds_per_episode_mean"),
        "encode_seconds_total": manifest.get("encode_seconds_total"),
    }
    print(json.dumps(out, indent=2))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
