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
          "full": "#6b6b6b"}
MARKERS = {"random": "o", "rules": "s", "surprise": "D", "surprise_only": "^"}
LABELS = {"random": "random", "rules": "rules-only", "surprise": "surprise + rules",
          "surprise_only": "surprise only", "full": "full pool"}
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
        cell = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs],
                "n_train_episodes": rs[0]["n_train_episodes"]}
        for split in ("test_all", "test_clean"):
            if not all(split in r for r in rs):
                continue
            for metric in ("rollout_l1", "rollout_l1_poolnorm", "one_step_l1"):
                if all(metric in r[split] for r in rs):
                    mean, std = _mean_std([r[split][metric] for r in rs])
                    cell[f"{split}.{metric}.mean"], cell[f"{split}.{metric}.std"] = mean, std
        out.setdefault(m, {})[k] = cell
    return out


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
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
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
                    label=LABELS[meth])
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{int(round(f * 100))}%" for f in fractions])
    ax.set_xlabel("fraction of pool episodes kept", color=INK)
    ax.set_ylabel(f"test rollout L1 at horizon {horizon} (lower is better)", color=INK)
    ax.set_title(f"Data kept vs. test rollout error{subtitle}", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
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
                        markevery=3, label=LABELS[meth])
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
