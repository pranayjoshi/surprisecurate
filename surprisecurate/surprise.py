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

METHODS = ("random", "rules", "surprise", "surprise_topk", "surprise_only")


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


def _bands(scores: dict[str, float], drop_top: float, low_q: float):
    """Sorted ids, their scores (non-finite -> inf), and the top / boring thresholds over finite scores."""
    ids = sorted(scores)
    s = np.array([_key(scores[i]) for i in ids])
    finite = s[np.isfinite(s)]
    hi = np.quantile(finite, 1 - drop_top) if len(finite) and drop_top > 0 else np.inf
    lo = np.quantile(finite, low_q) if len(finite) and low_q > 0 else -np.inf
    return ids, s, hi, lo


def rank_percentile(scores: dict[str, float]) -> dict[str, float]:
    """(average rank + 1) / n over the finite scores, in (0, 1]; non-finite scores get 1.0."""
    ids = sorted(scores)
    fin = [i for i in ids if math.isfinite(scores[i])]
    out = {i: 1.0 for i in ids}
    vals = np.array([scores[i] for i in fin])
    order = np.argsort(vals, kind="stable")
    ranks = np.empty(len(fin))
    j = 0
    while j < len(order):  # average ranks over ties
        k = j
        while k + 1 < len(order) and vals[order[k + 1]] == vals[order[j]]:
            k += 1
        ranks[order[j:k + 1]] = (j + k) / 2
        j = k + 1
    for i, r in zip(fin, ranks):
        out[i] = (r + 1) / len(fin)
    return out


def surprise_select(scores: dict[str, float], n_keep: int, flags: dict[str, bool] | None,
                    drop_top: float = 0.05, low_q: float = 0.30, low_keep: float = 0.25,
                    alpha: float = 2.0, seed: int = 0) -> tuple[list[str], dict]:
    """Default "surprise" rule: seeded weighted sampling WITHOUT replacement from the eligible band.

    Quantiles and rank-percentiles are over all scored pool episodes.

    1. drop the extreme top (score >= (1-drop_top) quantile; non-finite always counts as top)
    2. drop flagged episodes (if flags given)
    3. every remaining episode is eligible, with weight  w = pct ** alpha * (low_keep if boring else 1),
       where pct = rank-percentile of its score in (0, 1] and "boring" = score <= low_q quantile.
    4. draw n_keep eligible episodes without replacement with probability proportional to w
       (Efraimidis-Spirakis keys log(u)/w; u is drawn per id in sorted-id order from a seeded RNG,
       so "surprise" and "surprise_only" use the same keys and differ only where flags matter).
    5. if fewer than n_keep are eligible, fill from extreme-top ones (lowest first), then flagged ones
       (lowest first). Always returns exactly n_keep when enough exist.

    Why rank-percentile and alpha=2 (default): ranks are scale-free, so the rule behaves the same on the
    narrow clean-data scores (0.124-0.154 in v1) and on planted-corruption scores with a long tail.
    Measured with this function on 80 synthetic scores, 20 seeds, default bands: alpha=2 keeps the
    "prefer middle-high" intent (mean rank-percentile of the kept set 0.71 / 0.69 / 0.64 at keep
    20 / 40 / 60%, about 0.5 for random) while subsets really change with the seed (mean pairwise
    Jaccard 0.22 / 0.50 / 0.81, vs 1.00 for the top-k rule and 0.11 / 0.25 / 0.43 for random).
    alpha=1 gives 0.18 / 0.43 / 0.71 (pct 0.66 / 0.65 / 0.62); alpha=3 gives 0.26 / 0.58 / 0.84.
    alpha=0 is uniform over the eligible band; alpha -> inf approaches the top-k rule.
    """
    flags = flags or {}
    ids, s, hi, lo = _bands(scores, drop_top, low_q)
    n_keep = min(n_keep, len(ids))
    pct = rank_percentile(scores)
    rng = random.Random(f"surprise-sample-{seed}")
    u = {i: 1.0 - rng.random() for i in ids}  # in (0, 1]; drawn for every id so keys are coupled across rules

    top, flagged_out, boring, cand, w = [], [], [], [], {}
    for i, v in zip(ids, s):
        if not np.isfinite(v) or (drop_top > 0 and v >= hi):
            top.append(i)
        elif flags.get(i, False):
            flagged_out.append(i)
        else:
            cand.append(i)
            is_boring = v <= lo
            if is_boring:
                boring.append(i)
            w[i] = pct[i] ** alpha * (low_keep if is_boring else 1.0)
    # weight 0 (only with low_keep=0) -> key -inf: taken last among eligible, before the top/flagged fill
    sample_key = {i: (math.log(u[i]) / w[i] if w[i] > 0 else -math.inf) for i in cand}
    order = sorted(cand, key=lambda i: (sample_key[i], scores[i]), reverse=True)
    chosen = order[:n_keep]
    by = lambda i: _key(scores[i])  # noqa: E731
    fill_order = sorted(top, key=by) + sorted(flagged_out, key=by)
    filled = fill_order[:max(0, n_keep - len(chosen))]
    chosen = chosen + filled
    cs = set(chosen)
    detail = {"rule": "sampled", "alpha": alpha, "threshold_top": float(hi), "threshold_low": float(lo),
              "dropped_top": sorted(set(top) - cs, key=by, reverse=True),
              "dropped_flagged": sorted(set(flagged_out) - cs),
              "dropped_boring": sorted(set(boring) - cs, key=by),
              "dropped_not_needed": sorted(set(cand) - set(boring) - cs, key=by, reverse=True),
              "n_eligible": len(cand), "n_boring_kept": len(set(boring) & cs),
              "mean_pct_kept": float(np.mean([pct[i] for i in chosen])) if chosen else None,
              "filled": filled}
    return chosen, detail


def surprise_select_topk(scores: dict[str, float], n_keep: int, flags: dict[str, bool] | None,
                         drop_top: float = 0.05, low_q: float = 0.30, low_keep: float = 0.25,
                         seed: int = 0) -> tuple[list[str], dict]:
    """v1 rule, kept as the "surprise_topk" ablation (deterministic ranking; at keep fractions where the
    boring bottom is never reached the subset is identical for every seed).

    1. drop the extreme top (score >= (1-drop_top) quantile; non-finite always counts as top)
    2. drop flagged episodes (if flags given)
    3. downsample the boring bottom (score <= low_q quantile): keep each with prob low_keep
    4. prefer the informative middle-high: sort the remaining candidates by score, take the top n_keep
    5. if short, fill (in order) from: boring ones dropped in 3 (highest score first), extreme-top ones
       (lowest first), flagged ones (lowest first). Always returns exactly n_keep when enough exist.
    """
    flags = flags or {}
    ids, s, hi, lo = _bands(scores, drop_top, low_q)
    n_keep = min(n_keep, len(ids))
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
    detail = {"rule": "topk", "threshold_top": float(hi), "threshold_low": float(lo),
              "dropped_top": sorted(set(top) - set(chosen), key=by, reverse=True),
              "dropped_flagged": sorted(set(flagged_out) - set(chosen)),
              "dropped_boring": sorted(set(boring_out) - set(chosen), key=by),
              "dropped_not_needed": sorted(set(cand) - set(chosen), key=by, reverse=True),
              "filled": filled}
    return chosen, detail


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def mean_pairwise_jaccard(subsets: list) -> float | None:
    pairs = [jaccard(subsets[i], subsets[j]) for i in range(len(subsets)) for j in range(i + 1, len(subsets))]
    return float(np.mean(pairs)) if pairs else None


def build_subsets(scores: dict[str, float], keep: float, flags: dict[str, bool] | None = None,
                  drop_top: float = 0.05, low_q: float = 0.30, low_keep: float = 0.25,
                  seed: int = 0, with_detail: bool = False, alpha: float = 2.0) -> dict:
    """Equal-size subsets of the scored pool: random | rules | surprise | surprise_topk | surprise_only | full.

    rules = random sample of rule-passing episodes (filled at random from flagged ones if too few).
    surprise = sampled rule with rule flags (`surprise_select`); surprise_only = the same rule and the
    same random keys ignoring flags (identical to surprise whenever the flags change nothing);
    surprise_topk = the deterministic v1 rule with rule flags (`surprise_select_topk`).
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
    surprise, d1 = surprise_select(scores, n_keep, flags, alpha=alpha, **kw)
    surprise_only, d2 = surprise_select(scores, n_keep, None, alpha=alpha, **kw)
    topk, d3 = surprise_select_topk(scores, n_keep, flags, **kw)
    out = {"random": rand, "rules": rules, "surprise": surprise, "surprise_topk": topk,
           "surprise_only": surprise_only, "full": ids}
    for m in METHODS:
        assert len(out[m]) == n_keep and len(set(out[m])) == n_keep, (m, len(out[m]), n_keep)
    if with_detail:
        out["detail"] = {"n_keep": n_keep, "rules_filled_from_flagged": n_keep - min(n_keep, len(clean)),
                         "surprise": d1, "surprise_only": d2, "surprise_topk": d3}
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
    p.add_argument("--alpha", type=float, default=2.0, help="sampled rule: weight = rank-percentile ** alpha")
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
        subsets = build_subsets(scores, args.keep, flags, args.drop_top, args.low_q, args.low_keep, args.seed,
                                alpha=args.alpha)
        args.out.write_text(json.dumps(subsets, indent=1))
        print({k: len(v) for k, v in subsets.items()})


if __name__ == "__main__":
    main()
