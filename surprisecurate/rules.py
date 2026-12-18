"""Rules-only baseline: cheap heuristic checks per episode (a stand-in for Physlint).

Signals use only actions, lengths and consecutive-latent distances; no trained model.
Thresholds are relative to reference statistics fit on the POOL (never on TEST), then
applied to any episode (pool or test).

Rules and reason names:
    nonfinite     NaN/Inf in latents or actions
    too_short / too_long   length vs the pool median
    static_arm    action std well below the pool's
    action_spike  one action step far above the pool p99 of that joint
    frozen_span   a contiguous run of >= frozen_run latent steps whose L2 change is below
                  frozen_eps * the pool's median step distance (a frozen camera), or more than
                  frozen_max of all steps that small
    latent_jump   one consecutive latent distance above latent_jump_k * the pool's p99 step distance
                  (what a splice from another episode looks like, when the scene differs enough)
External flags (Physlint, see physlint_flags.py) are merged in as reason "external".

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

from .data import load_cache, make_split, read_split


@dataclass
class RuleConfig:
    min_len: int = 20            # absolute minimum steps
    len_lo: float = 0.5          # flag T < len_lo * median pool length
    len_hi: float = 2.0          # flag T > len_hi * median pool length
    static_frac: float = 0.4     # flag action motion < static_frac * median pool motion (static arm)
    spike_k: float = 2.5         # flag any |a_{t+1}-a_t| > spike_k * pool p99 of that joint (action spike)
    frozen_eps: float = 0.3      # a step is "frozen" if latent L2 change < frozen_eps * pool median step distance
    frozen_run: int = 4          # flag if this many consecutive steps are frozen (4 steps = 0.8 s at 5 steps/s)
    frozen_max: float = 0.2      # ... or if more than this fraction of all steps are frozen
    latent_jump_k: float = 1.25  # flag any step distance > latent_jump_k * pool p99 step distance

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
        "dz": (z0[1:] - z0[:-1]).norm(dim=1).numpy(),  # L2 distance between consecutive latents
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
        "dz_p99": float(max(np.quantile(dz, 0.99), 1e-12)),
    }


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest contiguous run of True in a 1-D boolean array."""
    best = cur = 0
    for m in np.asarray(mask, dtype=bool):
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def check_episode(ep: dict, ref: dict, cfg: RuleConfig) -> tuple[list[str], dict]:
    s = _raw_stats(ep)
    reasons = []
    T = s["T"]
    motion = float(np.mean(s["a_std"] / np.asarray(ref["a_std_scale"])))
    jump = float((s["da"] / np.asarray(ref["da_p99"])).max()) if len(s["da"]) else 0.0
    still = s["dz"] < cfg.frozen_eps * ref["dz_median"]
    frozen = float(still.mean()) if len(s["dz"]) else 1.0
    run = longest_run(still)
    latent_jump = float(s["dz"].max() / ref["dz_p99"]) if len(s["dz"]) and s["finite"] else 0.0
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
    if s["finite"] and (run >= cfg.frozen_run or frozen > cfg.frozen_max):
        reasons.append("frozen_span")
    if latent_jump > cfg.latent_jump_k:
        reasons.append("latent_jump")
    return reasons, {"T": T, "motion": motion, "max_jump": jump, "frozen_frac": frozen,
                     "frozen_run": run, "latent_jump": latent_jump}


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


# ----------------------------------------------------------------------------- audit (measurement only)

def _reason_table(flags: dict, ids: list[str]) -> dict[str, set[str]]:
    """{reason: {episode ids}} restricted to `ids`."""
    out: dict[str, set[str]] = {}
    keep = set(ids)
    for i, rs in flags["reasons"].items():
        if i in keep:
            for r in rs:
                out.setdefault(r, set()).add(i)
    return out


def clean_false_positives(episodes: list[dict], n_splits: int = 20, test_frac: float = 0.2, seed: int = 0,
                          cfg: RuleConfig | None = None) -> dict:
    """Clean-data false-positive rate per rule: random 80/20 splits of a CLEAN cache, thresholds fit on the 80,
    flags counted on the held-out 20 (so the rate is out-of-sample) and on the 80 (in-sample)."""
    import random as _r
    ids = sorted(e["id"] for e in episodes)
    by_id = {e["id"]: e for e in episodes}
    held = {"n": 0, "any": 0, "rules": {}}
    inn = {"n": 0, "any": 0, "rules": {}}
    for k in range(n_splits):
        sh = ids[:]
        _r.Random(f"fp-{seed}-{k}").shuffle(sh)
        n_t = max(1, round(test_frac * len(sh)))
        test_ids, pool_ids = sh[:n_t], sh[n_t:]
        flags = rule_flags([by_id[i] for i in sh], [by_id[i] for i in pool_ids], cfg)
        for tag, sel in (("held", test_ids), ("in", pool_ids)):
            acc = held if tag == "held" else inn
            acc["n"] += len(sel)
            acc["any"] += sum(bool(flags["reasons"][i]) for i in sel)
            for r, got in _reason_table(flags, sel).items():
                acc["rules"][r] = acc["rules"].get(r, 0) + len(got)
    return {"n_splits": n_splits, "held_out": held, "in_sample": inn}


RULE_REASONS = ("nonfinite", "too_short", "too_long", "static_arm", "action_spike", "frozen_span", "latent_jump")


def per_type_scores(flags: dict, planted: dict[str, str], eval_ids: list[str]) -> dict:
    """Precision/recall of each rule, and of the union, per corruption type.
    planted = {episode id: type}; eval_ids = the episodes scored (the planted ones are all inside it).
    precision(rule, type) = flagged-by-rule AND of that type / flagged-by-rule (any episode in eval_ids);
    recall(rule, type)    = flagged-by-rule AND of that type / of that type.
    Reasons "external" are not counted separately (they come from outside this module)."""
    types = sorted(set(planted.values()))
    ids = list(eval_ids)
    table = {r: set() for r in RULE_REASONS}
    table.update(_reason_table(flags, ids))
    table["ANY_RULE"] = {i for i in ids if any(r != "external" for r in flags["reasons"][i])}
    clean = [i for i in ids if i not in planted]
    out = {"n_eval": len(ids), "n_clean": len(clean), "n_by_type": {t: sum(v == t for v in planted.values()) for t in types},
           "rules": {}}
    for rule, got in sorted(table.items()):
        row = {"flagged": len(got), "clean_flagged": len(got & set(clean)),
               "clean_fp_rate": len(got & set(clean)) / max(1, len(clean))}
        for t in types:
            of_t = {i for i, v in planted.items() if v == t and i in set(ids)}
            tp = len(got & of_t)
            row[t] = {"tp": tp, "n": len(of_t), "recall": tp / max(1, len(of_t)),
                      "precision": tp / len(got) if got else None}
        out["rules"][rule] = row
    return out


def standin_corruptions(episodes: list[dict], frac: float = 0.4, seed: int = 0) -> tuple[list[dict], dict[str, str]]:
    """Latent-space stand-ins for the three planted corruption types on real clean episodes (nested-free, one pass):
    frozen_camera = repeat one latent over a 30-60% span; swapped_clip = another episode's latents at the same
    steps after a 30-70% cut; mismatched_actions = another episode's actions truncated to T.
    Returns (episodes with the corrupted ones replaced, {id: type}). Types dealt round-robin."""
    import random as _r
    rng = _r.Random(f"standin-{seed}")
    ids = sorted(e["id"] for e in episodes)
    by_id = {e["id"]: e for e in episodes}
    order = ids[:]
    rng.shuffle(order)
    n = round(frac * len(order))
    types = ["frozen_camera", "mismatched_actions", "swapped_clip"]
    rng.shuffle(types)
    planted, out = {}, dict(by_id)
    for k, i in enumerate(order[:n]):
        t = types[k % 3]
        e = by_id[i]
        z, a = e["z"].clone(), e["a"].clone()
        T = len(z)
        donors = [j for j in ids if j != i and len(by_id[j]["z"]) >= T] or [max((j for j in ids if j != i), key=lambda j: len(by_id[j]["z"]))]
        d = by_id[rng.choice(donors)]
        if t == "frozen_camera":
            n_fr = max(2, round(rng.uniform(0.3, 0.6) * T))
            s0 = rng.randint(0, T - n_fr)
            z[s0:s0 + n_fr] = z[s0]
        elif t == "swapped_clip":
            c = rng.randint(max(1, round(0.3 * T)), min(T - 1, round(0.7 * T)))
            idx = torch.clamp(torch.arange(c, T), max=len(d["z"]) - 1)
            z[c:] = d["z"][idx]
        else:
            idx = torch.clamp(torch.arange(T), max=len(d["a"]) - 1)
            a = d["a"][idx].clone()
        out[i] = {**e, "z": z, "a": a}
        planted[i] = t
    return [out[i] for i in ids], planted


def audit_main(args) -> None:
    cfg = RuleConfig.from_kv(args.rule)
    res: dict = {"config": asdict(cfg)}
    if args.planted:  # measure on a planted cache: fit on that cache's POOL, score pool + test
        split = read_split(args.split, args.planted)
        eps = load_cache(args.planted, split["pool"] + split["test"])
        corr = json.loads((args.planted / "corruption.json").read_text())["episodes"]
        planted = {i: v["type"] for i, v in corr.items()}
        pool = [e for e in eps if e["id"] in set(split["pool"])]
        flags = rule_flags(eps, pool, cfg)
        res["planted"] = {"cache": str(args.planted), "data": "planted cache",
                          "pool_only": per_type_scores(flags, planted, split["pool"]),
                          "pool_and_test": per_type_scores(flags, planted, split["pool"] + split["test"])}
    else:  # clean cache: out-of-sample false positives + latent-space stand-ins
        eps = load_cache(args.cache)
        res["clean_fp"] = clean_false_positives(eps, args.n_splits, cfg=cfg)
        agg: dict = {}
        for sd in range(args.n_splits):
            split = make_split([e["id"] for e in eps], 0.2, sd)
            ps, planted = standin_corruptions([e for e in eps if e["id"] in set(split["pool"])], args.frac, sd)
            test = [e for e in eps if e["id"] in set(split["test"])]
            flags = rule_flags(ps + test, ps, cfg)
            sc = per_type_scores(flags, planted, split["pool"])
            for rule, row in sc["rules"].items():
                a = agg.setdefault(rule, {"flagged": 0, "clean_flagged": 0, "n_clean": 0})
                a["flagged"] += row["flagged"]
                a["clean_flagged"] += row["clean_flagged"]
                a["n_clean"] += sc["n_clean"]
                for t, c in row.items():
                    if isinstance(c, dict):
                        b = a.setdefault(t, {"tp": 0, "n": 0})
                        b["tp"] += c["tp"]
                        b["n"] += c["n"]
        for rule, a in agg.items():
            for t, b in a.items():
                if isinstance(b, dict):
                    b["recall"] = b["tp"] / max(1, b["n"])
                    b["precision"] = b["tp"] / a["flagged"] if a["flagged"] else None
            a["clean_fp_rate"] = a["clean_flagged"] / max(1, a["n_clean"])
        res["standin"] = {"data": "latent-space stand-ins on real clean episodes", "frac_of_pool": args.frac,
                          "n_splits": args.n_splits, "rules": agg}
    text = json.dumps(res, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--split", type=Path, default=None)
    p.add_argument("--audit", action="store_true",
                   help="measure only: with --planted DIR (needs --split) the per-type precision/recall on a planted "
                        "cache; else the clean false-positive rate and latent-space stand-ins on --cache")
    p.add_argument("--planted", type=Path, default=None, help="planted cache dir with corruption.json (audit)")
    p.add_argument("--n-splits", type=int, default=20)
    p.add_argument("--frac", type=float, default=0.4, help="stand-in corrupted fraction of the pool")
    p.add_argument("--external-flags", type=Path, default=None)
    p.add_argument("--rule", action="append", default=[], help="override, e.g. --rule spike_k=8")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.audit:
        if args.planted is None and args.cache is None:
            p.error("--audit needs --cache (clean) or --planted DIR --split FILE")
        if args.planted is not None and args.split is None:
            p.error("--audit --planted needs --split")
        return audit_main(args)
    if args.cache is None or args.split is None or args.out is None:
        p.error("--cache, --split and --out are required")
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
