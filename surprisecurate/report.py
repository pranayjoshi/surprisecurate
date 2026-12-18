"""Aggregate sweep runs into report numbers, and draw the charts and galleries (matplotlib only)."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order (validated default palette, slots 1-4); full-data reference is neutral gray.
COLORS = {"random": "#257de0", "rules": "#f47230", "surprise": "#00b894", "surprise_only": "#f2a600",
          "surprise_topk": "#8e5bd0", "full": "#6b6b6b"}
MARKERS = {"random": "o", "rules": "s", "surprise": "D", "surprise_only": "^", "surprise_topk": "v"}
LABELS = {"random": "random", "rules": "rules-only", "surprise": "surprise + rules (sampled)",
          "surprise_only": "surprise only (sampled)", "surprise_topk": "surprise + rules, top-k (fixed subset)",
          "full": "full pool"}
# corruption types (corrupt.py) -> colours for detection charts
TYPE_COLORS = {"frozen_camera": "#257de0", "mismatched_actions": "#f47230", "swapped_clip": "#00b894"}
TYPE_FALLBACK = ["#f2a600", "#8e5bd0", "#d6457a", "#3aa8a0"]
INK, GRID, AXIS = "#1f1f1f", "#e7e7e7", "#c2c2c2"


def _mean_std(rows: list[list[float]] | list[float]) -> tuple[list[float] | float, list[float] | float]:
    x = np.asarray(rows, dtype=float)
    mean = x.mean(0)
    std = x.std(0, ddof=1) if len(x) > 1 else np.zeros_like(mean)
    return mean.tolist(), std.tolist()


def aggregate(runs: list[dict]) -> dict:
    """{method: {keep_str: {n_seeds, n_train_episodes, <metric>_mean/_std ...}}}. std is sample std over seeds."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        groups.setdefault((r["method"], f"{r['keep']:.2f}"), []).append(r)
    out: dict[str, dict] = {}
    for (m, k), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        reused = [r for r in rs if r.get("reused_from")]
        cell = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs],
                "n_train_episodes": rs[0]["n_train_episodes"],
                # runs whose training set and seed equal an earlier run's are reused, not retrained:
                # they are not independent evidence
                "n_reused": len(reused), "independent": not reused,
                "reused_from": sorted({r.get("reused_from_method") or r["reused_from"].split("_keep")[0]
                                       for r in reused})}
        if all("n_corrupt_train" in r for r in rs):
            mean, std = _mean_std([r["n_corrupt_train"] for r in rs])
            cell["n_corrupt_train.mean"], cell["n_corrupt_train.std"] = mean, std
            cell["n_corrupt_train.per_seed"] = [r["n_corrupt_train"] for r in rs]
        for split in ("test_all", "test_clean"):
            if not all(split in r for r in rs):
                continue
            for metric in ("rollout_l1", "rollout_l1_poolnorm", "one_step_l1"):
                if all(metric in r[split] for r in rs):
                    mean, std = _mean_std([r[split][metric] for r in rs])
                    cell[f"{split}.{metric}.mean"], cell[f"{split}.{metric}.std"] = mean, std
        out.setdefault(m, {})[k] = cell
    return out


def method_label(agg: dict, meth: str) -> str:
    """Legend label; says so when a method's runs were reused from another method (identical subsets)."""
    base = LABELS.get(meth, meth)
    cells = list(agg.get(meth, {}).values())
    n = sum(c.get("n_seeds", 0) for c in cells)
    r = sum(c.get("n_reused", 0) for c in cells)
    if not r:
        return base
    src = sorted({x for c in cells for x in c.get("reused_from", [])})
    src_s = ", ".join(LABELS.get(x, x).split(" (")[0] for x in src)
    if r == n:
        return f"{base} [NOT independent: = {src_s}]"
    return f"{base} [{r}/{n} runs reused: = {src_s}]"


def type_color(t: str, types: list[str]) -> str:
    if t in TYPE_COLORS:
        return TYPE_COLORS[t]
    extra = [x for x in types if x not in TYPE_COLORS]
    return TYPE_FALLBACK[extra.index(t) % len(TYPE_FALLBACK)] if t in extra else INK


def legend_below(fig, ax, n_items: int, fontsize: float = 8.5) -> None:
    """Legend under the axes in two columns, so long labels never cover data."""
    rows = math.ceil(n_items / 2)
    ax.legend(frameon=False, fontsize=fontsize, labelcolor=INK, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.14))
    fig.set_figheight(fig.get_figheight() + 0.22 * rows)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=9)


def plot_data_kept(agg: dict, methods: list[str], fractions: list[float], horizon: int, path: Path,
                   split: str = "test_all", subtitle: str = "") -> None:
    key = f"{split}.rollout_l1"
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    _style(ax)
    if "full" in agg:
        cell = agg["full"]["1.00"]
        m, s = cell[key + ".mean"][horizon - 1], cell[key + ".std"][horizon - 1]
        ax.axhspan(m - s, m + s, color=COLORS["full"], alpha=0.12, linewidth=0)
        ax.axhline(m, color=COLORS["full"], linestyle="--", linewidth=1.5,
                   label=f"{LABELS['full']} (n={cell['n_train_episodes']}, ±1 sd band)")
    for j, meth in enumerate(methods):
        if meth not in agg:
            continue
        ks = [f"{f:.2f}" for f in fractions if f"{f:.2f}" in agg[meth]]
        x = [float(k) + (j - (len(methods) - 1) / 2) * 0.006 for k in ks]  # small dodge so bars don't overlap
        y = [agg[meth][k][key + ".mean"][horizon - 1] for k in ks]
        e = [agg[meth][k][key + ".std"][horizon - 1] for k in ks]
        ax.errorbar(x, y, yerr=e, color=COLORS[meth], marker=MARKERS[meth], markersize=6, linewidth=2,
                    capsize=3, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1,
                    linestyle=":" if agg[meth] and not any(c.get("independent", True) for c in agg[meth].values())
                    else "-", label=method_label(agg, meth))
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{int(round(f * 100))}%" for f in fractions])
    ax.set_xlabel("fraction of pool episodes kept", color=INK)
    ax.set_ylabel(f"test rollout L1 at horizon {horizon} (lower is better)", color=INK)
    ax.set_title(f"Data kept vs. test rollout error{subtitle}", color=INK, fontsize=11, loc="left")
    legend_below(fig, ax, len(ax.get_legend_handles_labels()[1]))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_horizon(agg: dict, methods: list[str], fractions: list[float], path: Path,
                 split: str = "test_all", subtitle: str = "") -> None:
    key = f"{split}.rollout_l1"
    n = len(fractions)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.6), dpi=150, sharey=True, squeeze=False)
    full = agg.get("full", {}).get("1.00")
    for ax, f in zip(axes[0], fractions):
        _style(ax)
        k = f"{f:.2f}"
        if full:
            h = np.arange(1, len(full[key + ".mean"]) + 1)
            ax.plot(h, full[key + ".mean"], color=COLORS["full"], linestyle="--", linewidth=1.5, label=LABELS["full"])
        if "_copy_last" in agg:
            cl = agg["_copy_last"][split]["rollout_l1"]
            ax.plot(np.arange(1, len(cl) + 1), cl, color=INK, linestyle=":", linewidth=1.2, label="copy last latent")
        for meth in methods:
            if meth in agg and k in agg[meth]:
                mu, sd = np.asarray(agg[meth][k][key + ".mean"]), np.asarray(agg[meth][k][key + ".std"])
                h = np.arange(1, len(mu) + 1)
                ax.plot(h, mu, color=COLORS[meth], linewidth=2, marker=MARKERS[meth], markersize=3.5,
                        markevery=3, label=method_label(agg, meth))
                ax.fill_between(h, mu - sd, mu + sd, color=COLORS[meth], alpha=0.15, linewidth=0)
        n_h = max([len(c[key + ".mean"]) for c in ([full] if full else [])]
                  + [len(agg[m][k][key + ".mean"]) for m in methods if m in agg and k in agg[m]] + [1])
        ax.set_xticks(sorted({1} | set(range(4, n_h + 1, 4))))
        ax.set_title(f"keep {int(round(f * 100))}%", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("rollout horizon (steps)", color=INK, fontsize=9)
    axes[0][0].set_ylabel("test rollout L1", color=INK)
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Test rollout error vs. horizon (mean ± 1 sd over seeds){subtitle}", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_gallery(rows: list[dict], thumbs: dict, path: Path, title: str) -> bool:
    """rows: [{"id", "label"}]; one row per episode, its 6 thumbnails left to right."""
    rows = [r for r in rows if r["id"] in thumbs]
    if not rows:
        return False
    n_frames = max(int(thumbs[r["id"]].shape[0]) for r in rows)
    cell = 1.25
    fig, axes = plt.subplots(len(rows), n_frames, figsize=(cell * n_frames + 0.2, (cell + 0.3) * len(rows) + 0.5),
                             dpi=110, squeeze=False)
    top = 1 - 0.5 / fig.get_figheight()
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=top - 0.02, wspace=0.03,
                        hspace=0.3 / cell + 0.05)
    for r_i, r in enumerate(rows):
        th = thumbs[r["id"]].numpy() if hasattr(thumbs[r["id"]], "numpy") else thumbs[r["id"]]
        for c in range(n_frames):
            ax = axes[r_i][c]
            ax.axis("off")
            if c < len(th):
                ax.imshow(th[c])
        axes[r_i][0].text(0.0, 1.04, r["label"], transform=axes[r_i][0].transAxes, fontsize=7.5, color=INK,
                          ha="left", va="bottom", clip_on=False)
    fig.suptitle(title, fontsize=9.5, color=INK, x=0.01, y=1 - 0.12 / fig.get_figheight(), ha="left", va="top")
    fig.savefig(path)
    plt.close(fig)
    return True


def fmt_score(v: float) -> str:
    return "inf (non-finite)" if not math.isfinite(v) else f"{v:.4g}"


# ----------------------------------------------------------------------------- ground-truth detection

def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney). inf ranks highest."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    x = np.asarray(pos + neg, dtype=float)
    x = np.where(np.isnan(x), np.inf, x)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    j = 0
    while j < len(order):
        k = j
        while k + 1 < len(order) and x[order[k + 1]] == x[order[j]]:
            k += 1
        ranks[order[j:k + 1]] = (j + k) / 2 + 1
        j = k + 1
    n_p, n_n = len(pos), len(neg)
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))


def precision_at_k(scores: dict[str, float], positives: set[str], k: int | None = None) -> float | None:
    """Fraction of the k highest-scoring ids that are positive; k defaults to the number of positives.
    Ties at the cut are broken by id (deterministic)."""
    k = len(positives) if k is None else k
    if k <= 0:
        return None
    key = lambda i: (scores[i] if not math.isnan(scores[i]) else math.inf, i)  # noqa: E731
    top = sorted(scores, key=key, reverse=True)[:k]
    return sum(i in positives for i in top) / k


def detection_report(truth: dict[str, str], pool_ids: list[str], scores: dict[str, float],
                     pool_flags: dict[str, bool], subsets: list[tuple[str, float, int, list[str]]]) -> dict:
    """Ground-truth view of the planted corruption (pool only).

    truth: {id: corruption type} for corrupted pool episodes (absent = clean).
    surprise: AUROC and precision@k (k = number corrupted) of the OOF score. Overall = all corrupted vs
      clean; per type = that type vs clean (other types left out).
    rules: precision/recall of the rule flags; per type: recall, and precision vs clean (flagged
      episodes of that type / flagged episodes of that type or clean).
    dropped: per method and keep fraction, the fraction of corrupted pool episodes NOT in the subset
      (mean and per seed; random drops 1 - keep in expectation).
    """
    pool = sorted(pool_ids)
    corrupt = {i for i in pool if i in truth}
    clean = [i for i in pool if i not in truth]
    types = sorted({truth[i] for i in corrupt})
    sc = {i: float(scores[i]) for i in pool}

    def surprise_block(pos: set[str]) -> dict:
        ids = clean + sorted(pos)
        return {"n": len(pos), "n_clean": len(clean),
                "auroc": auroc([sc[i] for i in ids], [i in pos for i in ids]),
                "precision_at_k": precision_at_k({i: sc[i] for i in ids}, pos), "k": len(pos)}

    def rules_block(pos: set[str]) -> dict:
        ids = clean + sorted(pos)
        flagged = {i for i in ids if pool_flags.get(i, False)}
        tp = len(flagged & pos)
        return {"n": len(pos), "n_flagged": len(flagged), "true_positives": tp,
                "precision": tp / len(flagged) if flagged else None,
                "recall": tp / len(pos) if pos else None}

    by_type = {t: {i for i in corrupt if truth[i] == t} for t in types}
    out = {"n_pool": len(pool), "n_corrupt": len(corrupt), "n_clean": len(clean),
           "counts_by_type": {t: len(v) for t, v in by_type.items()},
           "surprise": {"overall": surprise_block(corrupt), "by_type": {t: surprise_block(v) for t, v in by_type.items()}},
           "rules": {"overall": rules_block(corrupt), "by_type": {t: rules_block(v) for t, v in by_type.items()},
                     "n_clean_flagged": sum(pool_flags.get(i, False) for i in clean)},
           "dropped": {}}
    cells: dict[tuple[str, str], list[tuple[int, list[str]]]] = {}
    for m, f, s, ids in subsets:
        cells.setdefault((m, f"{f:.2f}"), []).append((s, ids))
    for (m, k), rows in sorted(cells.items()):
        rows.sort()
        per_seed = [1 - len(corrupt & set(ids)) / len(corrupt) if corrupt else None for _, ids in rows]
        cell = {"seeds": [s for s, _ in rows], "frac_corrupt_dropped.per_seed": per_seed,
                "frac_corrupt_dropped.mean": float(np.mean(per_seed)) if corrupt else None,
                "n_corrupt_kept.per_seed": [len(corrupt & set(ids)) for _, ids in rows],
                "by_type": {t: float(np.mean([1 - len(v & set(ids)) / len(v) for _, ids in rows]))
                            for t, v in by_type.items()}}
        out["dropped"].setdefault(m, {})[k] = cell
    return out
