"""Offline planning eval: can CEM on a checkpoint recover the actions a robot actually took?

For each TEST episode we draw fixed, seeded (start t0, goal t0+H) pairs, H in {4, 8} latent steps
(0.8 s / 1.6 s at 5 steps/s). The planner gets the start latent z[t0], the goal latent z[t0+H], the
current action a[t0-1] (warm start) and H, and returns H joint-position targets. Since a[t] is the
commanded target that produces z[t+1], the recorded a[t0 .. t0+H-1] is one action sequence that really
took the arm from z[t0] to z[t0+H]: the primary metric compares the plan to it, so it is grounded in
recorded data the model never trained on, not in the model's own opinion of its plan.

Primary metric (joint-space L1 in the dataset's units: degrees for the five arm joints, 0-100 for the
gripper; mean over the 6 dims):
    final_l1   |plan[H-1] - a[t0+H-1]|  the final joint target, the part the goal latent pins down
    seq_l1     the same, averaged over all H steps (intermediate steps are only weakly identifiable)
    success    fraction of pairs with final_l1 <= eps (default 5.0 units, about one 0.2 s step of typical
               motion: the mean per-step |a[t+1]-a[t]| over the clean POOL is 4.3); a proxy, not a task success
    *_moving   the same over pairs where holding the current action misses the final target by > eps
Baselines on the same pairs, no model: hold a[t0-1]; the mean POOL action; and linear interpolation
from a[t0-1] to the true final action (an ORACLE reference: it is given the answer's last step, so its
final_l1 is 0 by construction and only its seq_l1 is informative).
Secondary, MODEL-INTERNAL (not grounded): the checkpoint's predicted raw-latent L1 to the goal at the
end of its plan, and, for comparison, at the end of the hold and the recorded action sequences.
Diagnostic, model-ranked but grounded in recorded actions: action retrieval. The model ranks every
same-H pair's recorded motion (replayed from this pair's current action) by predicted distance to this
pair's goal; retrieval_top1 / retrieval_rank say how often / how high the true motion ranks. No
optimiser is involved, so it separates "the model knows the actions" from "CEM can exploit the model".

The pairs depend only on the TEST episodes, the horizons, --pairs-per-episode and --seed, so every
checkpoint (and the baselines) is scored on identical pairs; CEM noise is seeded the same way for every
checkpoint. CEM settings (planner.CEM_DEFAULTS) were chosen on POOL episodes held out from a 16-episode
model, never on TEST.

    python -m surprisecurate.plan_eval --results results [--cache cache] [--pairs-per-episode 5]
           [--horizons 4 8] [--seed 0]
writes DIR/plan_report.json and DIR/plan_vs_data_kept.png.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from .data import assert_no_test, load_cache, pick_device, read_split
from .planner import CEM_DEFAULTS, cem_plan_batch, plan_cost
from .predictor import LatentPredictor, load_checkpoint

DEFAULT_EPS = 5.0
STEPS_PER_SECOND = 5


# ----------------------------------------------------------------------------- pairs

def _finite_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(x.float()).all(1)


def make_pairs(episodes: list[dict], horizons=(4, 8), per_episode: int = 5, seed: int = 0) -> list[dict]:
    """Seeded (episode, t0, H) pairs. Valid t0: 1 <= t0 and t0 + H <= T - 1, with z[t0..t0+H] and
    a[t0-1..t0+H-1] finite. Depends only on the episodes' ids/lengths/finiteness and the arguments."""
    pairs = []
    for ep in sorted(episodes, key=lambda e: e["id"]):
        okz, oka = _finite_rows(ep["z"]), _finite_rows(ep["a"])
        T = len(ep["z"])
        for H in horizons:
            valid = [t0 for t0 in range(1, T - H) if okz[t0:t0 + H + 1].all() and oka[t0 - 1:t0 + H].all()]
            rng = random.Random(f"plan-pairs-{seed}-{ep['id']}-{H}")
            for t0 in sorted(rng.sample(valid, min(per_episode, len(valid)))):
                pairs.append({"ep": ep["id"], "t0": t0, "H": H})
    return pairs


def pairs_hash(pairs: list[dict]) -> str:
    return hashlib.sha1(json.dumps(pairs, sort_keys=True).encode()).hexdigest()[:12]


def pair_tensors(episodes: list[dict], pairs: list[dict]) -> dict[int, dict]:
    """{H: {z0 [P,D], zg [P,D], a_prev [P,A], a_true [P,H,A], idx [P] (index into pairs)}}."""
    by = {e["id"]: e for e in episodes}
    out: dict[int, dict] = {}
    for H in sorted({p["H"] for p in pairs}):
        sel = [(k, p) for k, p in enumerate(pairs) if p["H"] == H]
        z0 = torch.stack([by[p["ep"]]["z"][p["t0"]].float() for _, p in sel])
        zg = torch.stack([by[p["ep"]]["z"][p["t0"] + H].float() for _, p in sel])
        a_prev = torch.stack([by[p["ep"]]["a"][p["t0"] - 1].float() for _, p in sel])
        a_true = torch.stack([by[p["ep"]]["a"][p["t0"]:p["t0"] + H].float() for _, p in sel])
        out[H] = {"z0": z0, "zg": zg, "a_prev": a_prev, "a_true": a_true, "idx": [k for k, _ in sel]}
    return out


# ----------------------------------------------------------------------------- metrics

def action_metrics(plan: torch.Tensor, a_true: torch.Tensor, a_prev: torch.Tensor, eps: float) -> dict:
    """plan, a_true [P, H, A] raw. Joint-space L1 in dataset units (mean over action dims)."""
    plan, a_true, a_prev = plan.float().cpu(), a_true.float().cpu(), a_prev.float().cpu()
    fin = (plan[:, -1] - a_true[:, -1]).abs()
    final = fin.mean(-1)
    seq = (plan - a_true).abs().mean((-1, -2))
    moving = (a_prev - a_true[:, -1]).abs().mean(-1) > eps  # pairs where holding still misses the target
    out = {"n_pairs": len(final), "final_l1": final.mean().item(), "seq_l1": seq.mean().item(),
           "success": (final <= eps).float().mean().item(), "final_l1_per_dim": fin.mean(0).tolist(),
           "n_moving": int(moving.sum())}
    if moving.any():
        out.update({"final_l1_moving": final[moving].mean().item(), "seq_l1_moving": seq[moving].mean().item(),
                    "success_moving": (final[moving] <= eps).float().mean().item()})
    return out


def baseline_plans(T: dict, pool_mean: torch.Tensor) -> dict[str, torch.Tensor]:
    H = T["a_true"].shape[1]
    hold = T["a_prev"][:, None].expand(-1, H, -1)
    mean = pool_mean[None, None].expand_as(hold)
    w = torch.arange(1, H + 1, dtype=torch.float32)[None, :, None] / H
    interp = T["a_prev"][:, None] + w * (T["a_true"][:, -1:] - T["a_prev"][:, None])
    return {"hold": hold, "pool_mean": mean, "interp_oracle": interp}


def baselines(tensors: dict[int, dict], pool_mean: torch.Tensor, eps: float) -> dict:
    out = {}
    for H, T in tensors.items():
        out[str(H)] = {k: action_metrics(p, T["a_true"], T["a_prev"], eps)
                       for k, p in baseline_plans(T, pool_mean).items()}
    return out


@torch.no_grad()
def action_retrieval(model: LatentPredictor, T: dict, chunk: int = 16) -> dict:
    """Diagnostic that no optimiser can exploit: for each pair i, score P candidate sequences with the model
    (the recorded motion of every same-H pair j, replayed from this pair's current action:
    a_prev_i + (a_true_j - a_prev_j)) and find where the pair's own recorded sequence ranks.
    top1 = fraction ranked first (chance 1/P); rank = mean rank percentile (0 best, chance about 0.5)."""
    dev = next(model.parameters()).device
    z0, zg = T["z0"].to(dev), T["zg"].to(dev)
    a_prev, a_true = T["a_prev"].to(dev), T["a_true"].to(dev)
    rel = a_true - a_prev[:, None]  # [P, H, A]
    P = len(z0)
    ranks = []
    for i in range(0, P, chunk):
        j = min(P, i + chunk)
        cand = a_prev[i:j, None, None] + rel[None]  # [c, P, H, A]
        c = j - i
        cost = plan_cost(model, z0[i:j, None].expand(-1, P, -1).reshape(c * P, -1),
                         zg[i:j, None].expand(-1, P, -1).reshape(c * P, -1),
                         cand.reshape(c * P, *rel.shape[1:])).view(c, P)
        own = cost[torch.arange(c), torch.arange(i, j)]
        less = (cost < own[:, None]).sum(1).float()
        ties = (cost == own[:, None]).sum(1).float() - 1  # half-count ties, so a flat model scores chance
        ranks.append((less + 0.5 * ties).cpu())
    r = torch.cat(ranks)
    return {"retrieval_top1": (r == 0).float().mean().item(), "retrieval_rank": (r / max(1, P - 1)).mean().item(),
            "retrieval_candidates": P}


@torch.no_grad()
def plan_and_score(model: LatentPredictor, tensors: dict[int, dict], eps: float = DEFAULT_EPS, seed: int = 0,
                   cem: dict | None = None, keep_plans: bool = False, retrieval: bool = True) -> dict:
    """Plan every pair with CEM on `model`; score against the recorded actions (+ model-internal distances)."""
    cem = {**CEM_DEFAULTS, **(cem or {})}
    dev = next(model.parameters()).device
    res = {}
    for H, T in tensors.items():
        g = torch.Generator().manual_seed(seed * 1000 + H)  # same CEM noise for every checkpoint
        z0, zg, a_prev = T["z0"].to(dev), T["zg"].to(dev), T["a_prev"].to(dev)
        if dev.type == "mps":
            torch.mps.synchronize()
        t = time.time()
        plan = cem_plan_batch(model, z0, zg, H, a_init=a_prev, generator=g, **cem)
        if dev.type == "mps":
            torch.mps.synchronize()
        secs = time.time() - t
        r = action_metrics(plan, T["a_true"], T["a_prev"], eps)
        hold = a_prev[:, None].expand(-1, H, -1)
        r["model_internal"] = {
            "latent_l1_to_goal_plan": plan_cost(model, z0, zg, plan).mean().item(),
            "latent_l1_to_goal_hold": plan_cost(model, z0, zg, hold).mean().item(),
            "latent_l1_to_goal_recorded": plan_cost(model, z0, zg, T["a_true"].to(dev)).mean().item(),
            "latent_l1_start_to_goal": (z0 - zg).abs().mean(-1).mean().item(),
        }
        if retrieval:
            r.update(action_retrieval(model, T))
        r["plan_seconds_total"] = secs
        r["seconds_per_plan"] = secs / max(1, len(T["idx"]))
        if keep_plans:
            r["plans"] = plan.cpu()
        res[str(H)] = r
    return res


# ----------------------------------------------------------------------------- aggregation

def _parse_name(path: Path, ck: dict) -> tuple[str, float, int]:
    m = re.match(r"(.+)_keep([0-9.]+)_seed(\d+)$", path.stem)
    method = ck.get("subset") or (m.group(1) if m else path.stem)
    keep = ck.get("keep", float(m.group(2)) if m else float("nan"))
    seed = ck.get("seed", int(m.group(3)) if m else 0)
    return str(method), float(keep), int(seed)


SCALARS = ("final_l1", "seq_l1", "success", "final_l1_moving", "seq_l1_moving", "success_moving",
           "retrieval_top1", "retrieval_rank")
INTERNAL = ("latent_l1_to_goal_plan", "latent_l1_to_goal_hold", "latent_l1_to_goal_recorded")


def aggregate(runs: list[dict]) -> dict:
    """{method: {keep: {H: {metric: {mean, std, n}}}}}; std is the sample std over seeds (0 if one seed)."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        groups.setdefault((r["method"], f"{r['keep']:.2f}"), []).append(r)
    out: dict = {}
    for (m, k), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        cell = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs], "n_train_episodes": rs[0]["n_train_episodes"]}
        for H in rs[0]["planning"]:
            hc = {}
            for key in SCALARS + INTERNAL:
                vals = [(r["planning"][H]["model_internal"] if key in INTERNAL else r["planning"][H]).get(key)
                        for r in rs]
                if any(v is None for v in vals):
                    continue
                x = np.asarray(vals, float)
                hc[key] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "n": len(x)}
            cell[H] = hc
        out.setdefault(m, {})[k] = cell
    return out


# ----------------------------------------------------------------------------- chart

def plot(agg: dict, base: dict, path: Path, metric: str = "final_l1", subtitle: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .report import AXIS, COLORS, GRID, INK, LABELS, MARKERS

    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK, labelsize=9)

    horizons = sorted(base, key=int)
    curve_methods = [m for m in agg if len(agg[m]) > 1 or m not in ("full", "untrained")]
    fracs = sorted({float(k) for m in curve_methods for k in agg[m]})
    fig, axes = plt.subplots(1, len(horizons), figsize=(5.0 * len(horizons), 4.4), dpi=150, squeeze=False)
    for ax, H in zip(axes[0], horizons):
        style(ax)
        ref_styles = {"hold": (":", "hold current action"), "pool_mean": ("-.", "mean POOL action"),
                      "interp_oracle": ((0, (1, 3)), "interp. to true final (oracle)")}
        for k, (ls, lab) in ref_styles.items():
            if metric == "final_l1" and k == "interp_oracle":
                continue  # 0 by construction
            ax.axhline(base[H][k][metric], color=INK, linestyle=ls, linewidth=1.1, label=lab)
        for m, color in (("full", COLORS["full"]), ("untrained", "#9b59b6")):
            if m in agg and m not in curve_methods:
                cell = next(iter(agg[m].values()))
                if H in cell and metric in cell[H]:
                    mu, sd = cell[H][metric]["mean"], cell[H][metric]["std"]
                    ax.axhspan(mu - sd, mu + sd, color=color, alpha=0.12, linewidth=0)
                    ax.axhline(mu, color=color, linestyle="--", linewidth=1.5,
                               label=f"{LABELS.get(m, m)} (n={cell['n_train_episodes']}, ±1 sd)")
        for j, m in enumerate(curve_methods):
            ks = sorted(agg[m], key=float)
            ks = [k for k in ks if H in agg[m][k] and metric in agg[m][k][H]]
            x = [float(k) + (j - (len(curve_methods) - 1) / 2) * 0.006 for k in ks]
            y = [agg[m][k][H][metric]["mean"] for k in ks]
            e = [agg[m][k][H][metric]["std"] for k in ks]
            ax.errorbar(x, y, yerr=e, color=COLORS.get(m, "#444444"), marker=MARKERS.get(m, "o"), markersize=6,
                        linewidth=2, capsize=3, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1,
                        label=LABELS.get(m, m))
        if fracs:
            ax.set_xticks(fracs)
            ax.set_xticklabels([f"{int(round(f * 100))}%" for f in fracs])
        ax.set_xlabel("fraction of pool episodes kept", color=INK)
        ax.set_title(f"H = {H} steps ({int(H) / STEPS_PER_SECOND:.1f} s)", color=INK, fontsize=10, loc="left")
    what = {"final_l1": "final joint-target L1", "seq_l1": "action-sequence L1"}.get(metric, metric)
    axes[0][0].set_ylabel(f"TEST planned vs. recorded {what}\n(dataset units, lower is better)", color=INK)
    axes[0][-1].legend(frameon=False, fontsize=7.5, labelcolor=INK)
    fig.suptitle(f"Offline CEM planning vs. data kept{subtitle}", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- CLI

def _pool_mean_action(cache: Path, pool_ids: list[str]) -> torch.Tensor:
    a = torch.cat([e["a"].float() for e in load_cache(cache, pool_ids)])
    ok = torch.isfinite(a).all(1)
    return a[ok].mean(0)


def check_no_leak(ck: dict, split: dict, what: str) -> None:
    if "train_ids" not in ck:
        raise AssertionError(f"{what} has no train_ids; cannot verify it never saw TEST episodes")
    assert_no_test(ck["train_ids"], split, what)


def run(results: Path, cache: Path | None = None, pairs_per_episode: int = 5, horizons=(4, 8), seed: int = 0,
        eps: float = DEFAULT_EPS, device: str = "auto", cem: dict | None = None, log: bool = True) -> dict:
    results = Path(results)
    say = print if log else (lambda *a, **k: None)
    if cache is None:
        rep = results / "report.json"
        cache = Path(json.loads(rep.read_text()).get("cache", "cache")) if rep.exists() else Path("cache")
    split = read_split(results / "split.json", cache)
    ckpts = sorted((results / "ckpt").glob("*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {results / 'ckpt'} (run the experiment with --save-ckpts)")
    loaded = []
    for p in ckpts:  # check every checkpoint for TEST leaks before planning anything
        ck = torch.load(p, map_location="cpu", weights_only=True)
        check_no_leak(ck, split, f"checkpoint {p.name}")
        loaded.append((p, {k: v for k, v in ck.items() if k != "state_dict"}))
    dev = pick_device(device)
    test = load_cache(cache, split["test"])
    pairs = make_pairs(test, horizons, pairs_per_episode, seed)
    assert {p["ep"] for p in pairs} <= set(split["test"])
    tensors = pair_tensors(test, pairs)
    h = pairs_hash(pairs)
    pool_mean = _pool_mean_action(cache, split["pool"])
    base = baselines(tensors, pool_mean, eps)
    cem = {**CEM_DEFAULTS, **(cem or {})}
    say(f"{len(ckpts)} checkpoints, {len(pairs)} pairs from {len(test)} TEST episodes "
        f"(hash {pairs_hash(pairs)}), device {dev}")
    for H, b in base.items():
        say(f"  baselines H={H}: " + "  ".join(f"{k} final={v['final_l1']:.2f} seq={v['seq_l1']:.2f}"
                                               for k, v in b.items()))
    runs, t_all = [], time.time()
    for p, meta in loaded:
        model, _ = load_checkpoint(p, dev)
        method, keep, s = _parse_name(p, meta)
        res = plan_and_score(model, tensors, eps, seed, cem)
        runs.append({"ckpt": p.name, "method": method, "keep": keep, "seed": s, "pairs_hash": h,
                     "n_train_episodes": meta.get("n_episodes", len(meta.get("train_ids", []))), "planning": res})
        say(f"  {p.stem:<30} " + "  ".join(
            f"H={H} final={r['final_l1']:.2f} seq={r['seq_l1']:.2f} succ={r['success']:.2f} "
            f"retr={r.get('retrieval_rank', float('nan')):.3f} "
            f"({r['seconds_per_plan'] * 1000:.0f} ms/plan)" for H, r in res.items()))
        del model
    total = time.time() - t_all
    agg = aggregate(runs)
    report = {
        "what": "offline CEM planning on TEST (start, goal) latent pairs: planned vs. recorded actions",
        "metric": {"primary": "final_l1 / seq_l1: joint-space L1 between planned and recorded actions, dataset "
                              "units (deg for joints 1-5, 0-100 gripper), mean over the 6 action dims",
                   "success": f"final_l1 <= eps (eps = {eps} dataset units); a proxy, not task success",
                   "moving": "pairs where hold's final_l1 > eps",
                   "retrieval": "rank of the recorded motion among all same-H pairs' motions under the model's "
                                "goal distance (top1: chance 1/n_candidates; rank: 0 best, chance ~0.5)",
                   "model_internal": "predicted raw-latent L1 to the goal; the model's own opinion, not grounded",
                   "std": "sample std over training seeds (not uncertainty over TEST pairs)"},
        "cache": str(cache), "results": str(results), "device": dev, "seed": seed, "eps": eps,
        "horizons": list(horizons), "pairs_per_episode": pairs_per_episode, "n_pairs": len(pairs),
        "n_test_episodes": len(test), "pairs_hash": pairs_hash(pairs), "pairs": pairs, "cem": cem,
        "pool_mean_action": pool_mean.tolist(), "baselines": base, "results_by_method": agg, "runs": runs,
        "timing": {"total_seconds": total, "n_checkpoints": len(ckpts), "seconds_per_checkpoint": total / len(ckpts)},
    }
    (results / "plan_report.json").write_text(json.dumps(report, indent=1))
    plot(agg, base, results / "plan_vs_data_kept.png",
         subtitle=f"  (TEST: {len(test)} eps, {len(pairs)} pairs)")
    say(f"wrote {results / 'plan_report.json'} and plan_vs_data_kept.png ({total:.0f}s)")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", type=Path, required=True, help="dir with split.json and ckpt/*.pt")
    p.add_argument("--cache", type=Path, default=None, help="default: the cache named in DIR/report.json, else cache/")
    p.add_argument("--pairs-per-episode", type=int, default=5)
    p.add_argument("--horizons", type=int, nargs="+", default=[4, 8])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eps", type=float, default=DEFAULT_EPS, help="success threshold on final_l1 (dataset units)")
    p.add_argument("--device", default="auto")
    for k, v in CEM_DEFAULTS.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = p.parse_args()
    run(a.results, a.cache, a.pairs_per_episode, tuple(a.horizons), a.seed, a.eps, a.device,
        {k: getattr(a, k) for k in CEM_DEFAULTS})


if __name__ == "__main__":
    main()
