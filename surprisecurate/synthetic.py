"""Synthetic cache generator that honours the cache contract, so the pipeline runs without V-JEPA 2.

Each episode: smooth target-joint actions a_t (A dims), arm state s_{t+1} = s_t + 0.3 (a_t - s_t),
latent z_t = nonlinear projection of s_t to D dims + scene offset + noise. Some episodes are made bad
on purpose (meta["synthetic_kind"]):

    normal        clean episode
    static        arm barely moves (boring; the static-arm rule catches it)
    short         clean but short (the length rule flags good data)
    frozen_cam    latent frozen for ~half the episode while actions move (frozen-latent rule + surprise)
    action_spike  sensor spikes in the recorded actions only (spike rule)
    action_nan    NaNs in the recorded actions (non-finite rule)
    desync        recorded actions lag the true ones by 12 steps (statistically normal: no rule fires)
    noisy_latent  corrupt video stream: large noise on the latents (no rule fires)

Usage:
    python -m surprisecurate.synthetic --out /tmp/synth_cache --n 100 --T 150 --D 1024 --A 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

KIND_FRACS = {"static": 0.06, "short": 0.04, "frozen_cam": 0.04, "action_spike": 0.03,
              "action_nan": 0.01, "desync": 0.06, "noisy_latent": 0.04}
BROKEN_KINDS = ("frozen_cam", "action_spike", "action_nan", "desync", "noisy_latent")


def _kinds(n: int, rng: np.random.Generator) -> list[str]:
    kinds = []
    for k, f in KIND_FRACS.items():
        kinds += [k] * max(1, round(f * n))
    kinds = kinds[: max(0, n - max(1, n // 2))]  # always keep at least half normal
    kinds += ["normal"] * (n - len(kinds))
    rng.shuffle(kinds)
    return kinds


def _thumbs(s: np.ndarray, frame_ids: np.ndarray, bg: np.ndarray, noisy: bool, rng) -> np.ndarray:
    imgs = np.empty((len(frame_ids), 128, 128, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:128, 0:128]
    for k, t in enumerate(frame_ids):
        img = np.empty((128, 128, 3), dtype=np.float32)
        img[:] = bg
        img[96:, :] = bg * 0.6 + 40  # table
        ex = 64 + 40 * np.tanh(s[t, 0])
        ey = 70 + 30 * np.tanh(s[t, 1])
        for u in np.linspace(0, 1, 40):  # arm link from base (64, 120)
            cx, cy = 64 + u * (ex - 64), 120 + u * (ey - 120)
            img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 9] = (230, 120, 40)
        r = 4 + 3 * (np.tanh(s[t, -1]) + 1)
        img[(xx - ex) ** 2 + (yy - ey) ** 2 <= r * r] = (40, 40, 40)
        if noisy:
            img += rng.normal(0, 60, img.shape)
        imgs[k] = np.clip(img, 0, 255).astype(np.uint8)
    return imgs


def make_synthetic_cache(out: Path, n_eps: int = 100, T: int = 150, D: int = 1024, A: int = 6,
                         seed: int = 0, kinds: list[str] | None = None) -> dict[str, str]:
    """Write ep_*.pt + manifest.json to `out`. Returns {episode id: kind}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    hid = 64
    P1 = rng.normal(0, 1.5 / np.sqrt(A), (A, hid))
    P2 = rng.normal(0, 1.0 / np.sqrt(hid), (hid, D))
    scale = np.exp(rng.normal(0, 0.5, D))  # heterogeneous per-dim scales, like real features
    base = rng.normal(0, 0.5, D)
    kinds = kinds or _kinds(n_eps, rng)
    out_kinds, manifest = {}, []
    for i, kind in enumerate(kinds):
        Ti = 30 if kind == "short" else int(rng.integers(int(0.8 * T), int(1.2 * T) + 1))
        t = np.arange(Ti)
        amp = rng.uniform(0.3, 1.0, (3, A)) * (0.02 if kind == "static" else 1.0)
        freq = rng.uniform(0.5, 3.0, (3, A))
        phase = rng.uniform(0, 2 * np.pi, (3, A))
        center = rng.normal(0, 0.3, A)
        a_true = center + (amp[:, None] * np.sin(2 * np.pi * freq[:, None] * t[None, :, None] / 150
                                                 + phase[:, None])).sum(0)
        a_true += rng.normal(0, 0.01, a_true.shape)
        s = np.zeros((Ti, A))
        s[0] = a_true[0] + rng.normal(0, 0.1, A)
        for k in range(Ti - 1):
            s[k + 1] = s[k] + 0.3 * (a_true[k] - s[k])
        scene = rng.normal(0, 0.1, D)
        z = (np.tanh(s @ P1) @ P2) * scale + base + scene + rng.normal(0, 0.01, (Ti, D)) * scale
        a = a_true.copy()
        s_vis = s.copy()
        if kind == "frozen_cam":
            t0 = int(rng.integers(Ti // 5, Ti // 3))
            t1 = min(Ti, t0 + Ti // 2)
            z[t0:t1] = z[t0]
            s_vis[t0:t1] = s[t0]
        elif kind == "action_spike":
            for tt in rng.choice(Ti, 3, replace=False):
                a[tt, rng.integers(A)] += rng.choice([-1, 1]) * 8.0
        elif kind == "action_nan":
            a[rng.choice(Ti, 3, replace=False), rng.integers(A)] = np.nan
        elif kind == "desync":
            a = np.concatenate([np.repeat(a_true[:1], 12, 0), a_true[:-12]])  # recorded actions lag by 12
        elif kind == "noisy_latent":
            z = z + rng.normal(0, 1.0, z.shape) * scale
        frame_ids = np.linspace(0, Ti - 1, 6).round().astype(int)
        bg = np.array([90, 110, 140]) + rng.normal(0, 15, 3)
        thumbs = _thumbs(s_vis, frame_ids, bg, kind == "noisy_latent", rng)
        ep_id = f"ep_{i:05d}"
        torch.save({
            "z": torch.from_numpy(z).half(),
            "a": torch.from_numpy(a.astype(np.float32)),
            "meta": {"repo_id": "synthetic/so101", "episode_index": i, "fps": 30, "stride": 1,
                     "frame_index": list(range(Ti)), "camera_key": "observation.images.synthetic",
                     "task": "synthetic reach", "synthetic_kind": kind},
            "thumbs": torch.from_numpy(thumbs),
        }, out / f"{ep_id}.pt")
        out_kinds[ep_id] = kind
        manifest.append({"id": ep_id, "T": Ti, "kind": kind})
    (out / "manifest.json").write_text(json.dumps(
        {"synthetic": True, "complete": True, "n_episodes": len(kinds), "z_dim": D, "a_dim": A,
         "seed": seed, "episodes": manifest}, indent=1))
    return out_kinds


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--T", type=int, default=150)
    p.add_argument("--D", type=int, default=1024)
    p.add_argument("--A", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    kinds = make_synthetic_cache(args.out, args.n, args.T, args.D, args.A, args.seed)
    counts = {k: list(kinds.values()).count(k) for k in sorted(set(kinds.values()))}
    print(f"wrote {len(kinds)} episodes to {args.out}: {counts}")


if __name__ == "__main__":
    main()
