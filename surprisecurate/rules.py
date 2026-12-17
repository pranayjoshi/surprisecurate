"""Rules-only baseline: cheap heuristic checks per episode (a stand-in for Physlint).

Signals use only actions, lengths and consecutive-latent distances; no trained model.
Thresholds are relative to reference statistics fit on the POOL (never on TEST), then
applied to any episode (pool or test).

Usage:
    python -m surprisecurate.rules --cache cache/ --split results/split.json --out results/flags.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from .data import load_cache, read_split


@dataclass
class RuleConfig:
    min_len: int = 20            # absolute minimum steps
    len_lo: float = 0.5          # flag T < len_lo * median pool length
    len_hi: float = 2.0          # flag T > len_hi * median pool length
    static_frac: float = 0.15    # flag action motion < static_frac * median pool motion (static arm)
    spike_k: float = 5.0         # flag any |a_{t+1}-a_t| > spike_k * pool p99 of that joint (action spike)
    frozen_eps: float = 0.01     # a step is "frozen" if latent change < frozen_eps * median pool change
    frozen_max: float = 0.2      # flag if more than this fraction of steps are frozen (frozen camera / dup)

    @classmethod
    def from_kv(cls, items: list[str] | None) -> "RuleConfig":
        cfg, types = cls(), {f.name: f.type for f in fields(cls)}
        for kv in items or []:
            k, v = kv.split("=", 1)
            if k not in types:
                raise KeyError(f"unknown rule setting {k}; have {sorted(types)}")
            setattr(cfg, k, int(v) if types[k] in (int, "int") else float(v))
        return cfg


def _raw_stats(ep: dict) -> dict:
    z, a = ep["z"].float(), ep["a"].float()
    finite = bool(torch.isfinite(z).all() and torch.isfinite(a).all())
    a0 = torch.nan_to_num(a, 0.0, 0.0, 0.0)
    z0 = torch.nan_to_num(z, 0.0, 0.0, 0.0)
    return {
        "T": len(z),
        "finite": finite,
        "a_std": a0.std(0).numpy() if len(a0) > 1 else np.zeros(a.shape[1]),
        "da": (a0[1:] - a0[:-1]).abs().numpy(),
        "dz": (z0[1:] - z0[:-1]).abs().mean(1).numpy(),
    }


def fit_reference(episodes: list[dict]) -> dict:
    """Pool-level reference stats the thresholds are relative to."""
    st = [_raw_stats(e) for e in episodes]
    st = [s for s in st if s["finite"]] or st
    a_std = np.stack([s["a_std"] for s in st])
    da = np.concatenate([s["da"] for s in st if len(s["da"])])
    dz = np.concatenate([s["dz"] for s in st if len(s["dz"])])
    return {
        "median_len": float(np.median([s["T"] for s in st])),
        "a_std_scale": np.maximum(np.median(a_std, 0), 1e-8).tolist(),
        "median_motion": 1.0,  # motion is expressed relative to a_std_scale, so the pool median is ~1
        "da_p99": np.maximum(np.quantile(da, 0.99, axis=0), 1e-8).tolist(),
        "dz_median": float(max(np.median(dz), 1e-12)),
    }


def check_episode(ep: dict, ref: dict, cfg: RuleConfig) -> tuple[list[str], dict]:
    s = _raw_stats(ep)
    reasons = []
    T = s["T"]
    motion = float(np.mean(s["a_std"] / np.asarray(ref["a_std_scale"])))
    jump = float((s["da"] / np.asarray(ref["da_p99"])).max()) if len(s["da"]) else 0.0
    frozen = float((s["dz"] < cfg.frozen_eps * ref["dz_median"]).mean()) if len(s["dz"]) else 1.0
    if not s["finite"]:
        reasons.append("nonfinite")
    if T < cfg.min_len or T < cfg.len_lo * ref["median_len"]:
        reasons.append("too_short")
    if T > cfg.len_hi * ref["median_len"]:
        reasons.append("too_long")
    if motion < cfg.static_frac * ref["median_motion"]:
        reasons.append("static_arm")
    if jump > cfg.spike_k:
        reasons.append("action_spike")
    if frozen > cfg.frozen_max:
        reasons.append("frozen_latent")
    return reasons, {"T": T, "motion": motion, "max_jump": jump, "frozen_frac": frozen}


def rule_flags(episodes: list[dict], ref_episodes: list[dict], cfg: RuleConfig | None = None) -> dict:
    """{"reasons": {id: [..]}, "stats": {id: {...}}, "reference": {...}, "config": {...}}."""
    cfg = cfg or RuleConfig()
    ref = fit_reference(ref_episodes)
    reasons, stats = {}, {}
    for e in episodes:
        reasons[e["id"]], stats[e["id"]] = check_episode(e, ref, cfg)
    return {"reasons": reasons, "stats": stats, "reference": ref, "config": asdict(cfg)}


def merge_external(flags: dict, external: dict[str, bool]) -> dict:
    """Add flags from an external json ({"ep_00012": true, ...}, e.g. Physlint) as reason 'external'."""
    for i, bad in external.items():
        if bad and i in flags["reasons"] and "external" not in flags["reasons"][i]:
            flags["reasons"][i].append("external")
    return flags


def flagged(flags: dict) -> dict[str, bool]:
    return {i: bool(r) for i, r in flags["reasons"].items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--external-flags", type=Path, default=None)
    p.add_argument("--rule", action="append", default=[], help="override, e.g. --rule spike_k=8")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    split = read_split(args.split, args.cache)
    pool = load_cache(args.cache, split["pool"])
    test = load_cache(args.cache, split["test"])
    flags = rule_flags(pool + test, pool, RuleConfig.from_kv(args.rule))
    if args.external_flags:
        merge_external(flags, json.loads(args.external_flags.read_text()))
    args.out.write_text(json.dumps(flags, indent=1))
    n = sum(bool(r) for i, r in flags["reasons"].items() if i in set(split["pool"]))
    print(f"wrote {args.out}: {n}/{len(pool)} pool episodes flagged")


if __name__ == "__main__":
    main()
