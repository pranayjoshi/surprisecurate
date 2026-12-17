"""Steps 3-4: out-of-fold surprise per POOL episode, then equal-size subsets for comparison.

Out-of-fold bookkeeping: pool episodes are shuffled (seeded) into K folds. For fold k a predictor is
trained on the other K-1 folds (and its normalisation stats are fit on those only); it scores only
fold k. The model records the ids it trained on (`model.train_ids`), and scoring refuses any episode
in that list. TEST episodes never enter this step.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .data import assert_no_test, load_cache, load_or_make_split, pick_device, read_split
from .predictor import LatentPredictor
from .train import train_predictor

METHODS = ("random", "rules", "surprise", "surprise_only")


@torch.no_grad()
def episode_surprise(model: LatentPredictor, ep: dict) -> float:
    """Mean one-step latent L1 error over the episode (raw latent units). Non-finite error -> inf."""
    if ep["id"] in set(getattr(model, "train_ids", ())):
        raise AssertionError(f"refusing to score {ep['id']} with a model trained on it")
    dev = next(model.parameters()).device
    z, a = ep["z"].float().to(dev), ep["a"].float().to(dev)
    if len(z) < 2:
        return math.inf
    err = (model.step(z[:-1], a[:-1]) - z[1:]).abs().mean(dim=-1)
    if not torch.isfinite(err).all():
        return math.inf
    return err.mean().item()


def assign_folds(ids: list[str], folds: int, seed: int = 0) -> dict[str, int]:
    ids = sorted(ids)
    random.Random(f"folds-{seed}").shuffle(ids)
    return {i: k % folds for k, i in enumerate(ids)}


def out_of_fold_scores(episodes: list[dict], folds: int = 5, seed: int = 0, log: bool = False, **train_kw) -> dict:
    """Returns {"scores": {id: float}, "fold_of": {id: k}, "folds": [{"fold", "train_ids", "scored_ids"}]}."""
    if folds < 2:
        raise ValueError("need at least 2 folds")
    fold_of = assign_folds([e["id"] for e in episodes], folds, seed)
    scores: dict[str, float] = {}
    record = []
    for k in range(folds):
        train_eps = [e for e in episodes if fold_of[e["id"]] != k]
        model = train_predictor(train_eps, seed=seed * 100 + k, log=log, **train_kw)
        scored = []
        for e in episodes:
            if fold_of[e["id"]] == k:
                scores[e["id"]] = episode_surprise(model, e)
                scored.append(e["id"])
        record.append({"fold": k, "train_ids": list(model.train_ids), "scored_ids": scored})
        del model
    check_oof(record, list(fold_of))
    return {"scores": scores, "fold_of": fold_of, "folds": record}


def check_oof(record: list[dict], ids: list[str]) -> None:
    """Every id scored exactly once, by a fold model that did not train on it."""
    seen = []
    for r in record:
        assert not set(r["train_ids"]) & set(r["scored_ids"]), f"fold {r['fold']} scored its own training data"
        seen += r["scored_ids"]
    assert sorted(seen) == sorted(ids), "each pool episode must be scored exactly once"


# ----------------------------------------------------------------------------- subsets

def _key(v: float) -> float:
    return v if math.isfinite(v) else float("inf")


def surprise_select(scores: dict[str, float], n_keep: int, flags: dict[str, bool] | None,
                    drop_top: float = 0.05, low_q: float = 0.30, low_keep: float = 0.25,
                    seed: int = 0) -> tuple[list[str], dict]:
    """README rule. Quantiles are over all scored pool episodes.

    1. drop the extreme top (score >= (1-drop_top) quantile; non-finite always counts as top)
    2. drop flagged episodes (if flags given)
    3. downsample the boring bottom (score <= low_q quantile): keep each with prob low_keep
    4. prefer the informative middle-high: sort the remaining candidates by score, take the top n_keep
    5. if short, fill (in order) from: boring ones dropped in 3 (highest score first), extreme-top ones
       (lowest first), flagged ones (lowest first). Always returns exactly n_keep when enough exist.
    """
    flags = flags or {}
    ids = sorted(scores)
    n_keep = min(n_keep, len(ids))
    s = np.array([_key(scores[i]) for i in ids])
    finite = s[np.isfinite(s)]
    hi = np.quantile(finite, 1 - drop_top) if len(finite) and drop_top > 0 else np.inf
    lo = np.quantile(finite, low_q) if len(finite) and low_q > 0 else -np.inf
    rng = random.Random(f"surprise-{seed}")

    top, flagged_out, boring_out, cand = [], [], [], []
    for i, v in zip(ids, s):
        if not np.isfinite(v) or (drop_top > 0 and v >= hi):
            top.append(i)
        elif flags.get(i, False):
            flagged_out.append(i)
        elif v <= lo and rng.random() >= low_keep:
            boring_out.append(i)
        else:
            cand.append(i)
    by = lambda i: _key(scores[i])  # noqa: E731
    cand.sort(key=by, reverse=True)
    chosen = cand[:n_keep]
    fill_order = (sorted(boring_out, key=by, reverse=True) + sorted(top, key=by) + sorted(flagged_out, key=by))
    filled = fill_order[:max(0, n_keep - len(chosen))]
    chosen = chosen + filled
    detail = {"threshold_top": float(hi), "threshold_low": float(lo),
              "dropped_top": sorted(set(top) - set(chosen), key=by, reverse=True),
              "dropped_flagged": sorted(set(flagged_out) - set(chosen)),
              "dropped_boring": sorted(set(boring_out) - set(chosen), key=by),
              "dropped_not_needed": sorted(set(cand) - set(chosen), key=by, reverse=True),
              "filled": filled}
    return chosen, detail


def build_subsets(scores: dict[str, float], keep: float, flags: dict[str, bool] | None = None,
                  drop_top: float = 0.05, low_q: float = 0.30, low_keep: float = 0.25,
                  seed: int = 0, with_detail: bool = False) -> dict:
    """Equal-size subsets of the scored pool: random | rules | surprise | surprise_only | full.

    rules = random sample of rule-passing episodes (filled at random from flagged ones if too few).
    surprise = README rule with rule flags; surprise_only = same rule ignoring flags.
    """
    flags = flags or {}
    ids = sorted(scores)
    n_keep = max(1, min(len(ids), round(keep * len(ids))))
    rand = random.Random(f"random-{seed}").sample(ids, n_keep)

    r = random.Random(f"rules-{seed}")
    clean = [i for i in ids if not flags.get(i, False)]
    bad = [i for i in ids if flags.get(i, False)]
    rules = r.sample(clean, min(n_keep, len(clean)))
    rules += r.sample(bad, n_keep - len(rules))

    kw = dict(drop_top=drop_top, low_q=low_q, low_keep=low_keep, seed=seed)
    surprise, d1 = surprise_select(scores, n_keep, flags, **kw)
    surprise_only, d2 = surprise_select(scores, n_keep, None, **kw)
    out = {"random": rand, "rules": rules, "surprise": surprise, "surprise_only": surprise_only, "full": ids}
    for m in METHODS:
        assert len(out[m]) == n_keep and len(set(out[m])) == n_keep, (m, len(out[m]), n_keep)
    if with_detail:
        out["detail"] = {"n_keep": n_keep, "rules_filled_from_flagged": n_keep - min(n_keep, len(clean)),
                         "surprise": d1, "surprise_only": d2}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", type=Path, default=Path("results/split.json"),
                   help="created (seeded) if missing; only POOL episodes are scored")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--val-frac", type=float, default=0.1, help="early-stopping holdout inside each fold's training set")
    p.add_argument("--device", default="auto")
    p.add_argument("--scores", type=Path, default=None)
    p.add_argument("--flags", type=Path, default=None,
                   help='rules.py output, or external json {"ep_00012": true, ...}')
    p.add_argument("--select", action="store_true")
    p.add_argument("--keep", type=float, default=0.4)
    p.add_argument("--drop-top", type=float, default=0.05)
    p.add_argument("--low-q", type=float, default=0.30)
    p.add_argument("--low-keep", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if not args.select:
        split = load_or_make_split(args.split, args.cache)
        episodes = load_cache(args.cache, split["pool"])
        res = out_of_fold_scores(episodes, args.folds, steps=args.steps, hidden=args.hidden, val_frac=args.val_frac,
                                 device=pick_device(args.device), log=True)
        assert_no_test(res["scores"], split, "scores")
        args.out.write_text(json.dumps(res, indent=1))
        print(f"wrote {len(res['scores'])} out-of-fold scores to {args.out}")
    else:
        split = read_split(args.split)
        data = json.loads(args.scores.read_text())
        scores = data.get("scores", data)
        assert_no_test(scores, split, "scores")
        flags = None
        if args.flags:
            f = json.loads(args.flags.read_text())
            flags = {i: bool(r) for i, r in f["reasons"].items()} if "reasons" in f else f
        subsets = build_subsets(scores, args.keep, flags, args.drop_top, args.low_q, args.low_keep, args.seed)
        args.out.write_text(json.dumps(subsets, indent=1))
        print({k: len(v) for k, v in subsets.items()})


if __name__ == "__main__":
    main()
