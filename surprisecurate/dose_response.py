"""Dose-response across corruption levels: does surprise's advantage over random grow with dirt?

    python -m surprisecurate.dose_response --runs results_p00 results_p10 results_p20 results_p40 \
        --keep 0.4 --horizon 8 --out figures/

Each --runs dir is one `surprisecurate.experiment` output (report.json + runs/), all made with the same
--split. The level of each dir is report.json["corruption"]["level"] (0 when the cache had no
corruption.json), or --levels to override. Writes to --out:

    dose_response.png      test rollout L1 at --horizon and --keep vs corruption level, one line per method
                           (mean ± 1 sample sd over seeds), plus the full-pool line
    dose_response_gap.png  method minus random, from seed-paired differences, mean and 95% t-interval
    detection.png          AUROC of OOF surprise vs ground truth, per corruption type, vs level
    dose_response.json     every plotted number, with the per-seed values

Paired design: seed s means the same training seed for every method and level, and (because the split
is shared and the random draw depends only on the seed and the pool ids) the same random subset at every
level; the json records whether random's training ids really were identical across levels.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import report as rep
from .report import AXIS as AXIS_GRAY
from .report import COLORS, INK, LABELS, MARKERS, plt

# two-sided 95% t quantiles, df 1..30; beyond that the normal 1.96 is used
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042]


def t975(df: int) -> float:
    return _T975[df - 1] if 1 <= df <= len(_T975) else 1.96


def _stats(vals: list[float]) -> dict:
    x = np.asarray(vals, dtype=float)
    n = len(x)
    out = {"n": n, "mean": float(x.mean()) if n else None, "sd": float(x.std(ddof=1)) if n > 1 else None}
    if n > 1:
        half = t975(n - 1) * out["sd"] / math.sqrt(n)
        out.update(ci95_lo=out["mean"] - half, ci95_hi=out["mean"] + half)
    else:
        out.update(ci95_lo=None, ci95_hi=None)
    return out


def load_experiment(d: Path) -> dict:
    d = Path(d)
    report = json.loads((d / "report.json").read_text())
    split = json.loads((d / "split.json").read_text())
    train_ids = {}
    for p in sorted((d / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        train_ids[(r["method"], f"{r['keep']:.2f}", r["seed"])] = r.get("train_ids")
    return {"dir": str(d), "report": report, "split": split, "train_ids": train_ids}


def collect(exps: list[dict], levels: list[float], keep: float, horizon: int, split_key: str = "test_all") -> dict:
    k = f"{keep:.2f}"
    methods: list[str] = []
    for e in exps:
        for r in e["report"]["runs"]:
            if r["method"] != "full" and r["method"] not in methods:
                methods.append(r["method"])
    order = [m for m in ("random", "rules", "surprise", "surprise_topk", "surprise_only") if m in methods]
    methods = order + [m for m in methods if m not in order]

    per_level = []
    for e, lvl in zip(exps, levels):
        runs = e["report"]["runs"]
        cell: dict = {"level": lvl, "dir": e["dir"], "methods": {}}
        avail = sorted({f"{r['keep']:.2f}" for r in runs if r["method"] != "full"})
        if k not in avail:
            raise ValueError(f"{e['dir']}: no runs at keep {k}; have {avail}")
        for m in methods + ["full"]:
            kk = "1.00" if m == "full" else k
            rs = sorted((r for r in runs if r["method"] == m and f"{r['keep']:.2f}" == kk), key=lambda r: r["seed"])
            if not rs:
                continue
            if len(rs[0][split_key]["rollout_l1"]) < horizon:
                raise ValueError(f"{e['dir']}: eval horizon {len(rs[0][split_key]['rollout_l1'])} < {horizon}")
            vals = {r["seed"]: r[split_key]["rollout_l1"][horizon - 1] for r in rs}
            c = {"seeds": sorted(vals), "values": [vals[s] for s in sorted(vals)], **_stats(list(vals.values())),
                 "n_reused": sum(bool(r.get("reused_from")) for r in rs),
                 "reused_from": sorted({r["reused_from"] for r in rs if r.get("reused_from")})}
            if all("n_corrupt_train" in r for r in rs):
                c["n_corrupt_train"] = [r["n_corrupt_train"] for r in rs]
            cell["methods"][m] = c
        # seed-paired differences vs random
        cell["gap_vs_random"] = {}
        rnd = cell["methods"].get("random")
        for m in methods:
            if m == "random" or m not in cell["methods"] or rnd is None:
                continue
            a = dict(zip(cell["methods"][m]["seeds"], cell["methods"][m]["values"]))
            b = dict(zip(rnd["seeds"], rnd["values"]))
            seeds = sorted(set(a) & set(b))
            diffs = [a[s] - b[s] for s in seeds]
            cell["gap_vs_random"][m] = {"seeds": seeds, "diffs": diffs, **_stats(diffs)}
        det = e["report"].get("detection")
        if det:
            cell["detection"] = {
                "surprise_auroc": {"overall": det["surprise"]["overall"]["auroc"],
                                   **{t: v["auroc"] for t, v in det["surprise"]["by_type"].items()}},
                "surprise_precision_at_k": {"overall": det["surprise"]["overall"]["precision_at_k"],
                                            **{t: v["precision_at_k"] for t, v in det["surprise"]["by_type"].items()}},
                "rules_recall": {"overall": det["rules"]["overall"]["recall"],
                                 **{t: v["recall"] for t, v in det["rules"]["by_type"].items()}},
                "counts_by_type": det["counts_by_type"],
                "frac_corrupt_dropped_mean": {m: v[k]["frac_corrupt_dropped.mean"]
                                              for m, v in det["dropped"].items() if k in v},
            }
        per_level.append(cell)

    # pairing check: random's training ids for a seed identical at every level?
    paired = {}
    for s in sorted({s for e in exps for (m, kk, s) in e["train_ids"] if m == "random" and kk == k}):
        ids = [e["train_ids"].get(("random", k, s)) for e in exps]
        paired[str(s)] = all(x is not None and x == ids[0] for x in ids)
    return {"keep": keep, "horizon": horizon, "metric": f"{split_key}.rollout_l1[h={horizon}]",
            "methods": methods, "levels": levels, "per_level": per_level,
            "random_subset_identical_across_levels": paired}


def _legend_label(res: dict, m: str) -> str:
    n = sum(c["methods"][m]["n"] for c in res["per_level"] if m in c["methods"])
    r = sum(c["methods"][m]["n_reused"] for c in res["per_level"] if m in c["methods"])
    base = LABELS.get(m, m)
    if r and r == n:
        return f"{base} [NOT independent: runs reused]"
    return f"{base} [{r}/{n} runs reused]" if r else base


def plot_dose(res: dict, path: Path, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    rep._style(ax)
    lv = [c["level"] for c in res["per_level"]]
    span = (max(lv) - min(lv)) or 1.0
    full = [(c["level"], c["methods"]["full"]) for c in res["per_level"] if "full" in c["methods"]]
    if full:
        ax.errorbar([x * 100 for x, _ in full], [c["mean"] for _, c in full],
                    yerr=[c["sd"] or 0 for _, c in full], color=COLORS["full"], linestyle="--", linewidth=1.5,
                    marker="o", markersize=4, capsize=3, label=f"{LABELS['full']} (100% of pool)")
    ms = res["methods"]
    for j, m in enumerate(ms):
        pts = [(c["level"], c["methods"][m]) for c in res["per_level"] if m in c["methods"]]
        x = [(lvl + (j - (len(ms) - 1) / 2) * 0.006 * span) * 100 for lvl, _ in pts]
        ax.errorbar(x, [c["mean"] for _, c in pts], yerr=[c["sd"] or 0 for _, c in pts], color=COLORS.get(m, INK),
                    marker=MARKERS.get(m, "o"), markersize=6, linewidth=2, capsize=3, elinewidth=1.2,
                    markeredgecolor="white", markeredgewidth=1, label=_legend_label(res, m),
                    linestyle=":" if "NOT independent" in _legend_label(res, m) else "-")
    ax.set_xticks([x * 100 for x in lv])
    ax.set_xticklabels([f"{round(x * 100)}%" for x in lv])
    ax.set_xlabel("pool episodes corrupted", color=INK)
    ax.set_ylabel(f"test rollout L1 at horizon {res['horizon']} (lower is better)", color=INK)
    ax.set_title(f"Keep {round(res['keep'] * 100)}% of the pool: rollout error vs corruption{subtitle}",
                 color=INK, fontsize=11, loc="left")
    rep.legend_below(fig, ax, len(ax.get_legend_handles_labels()[1]), fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_gap(res: dict, path: Path, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    rep._style(ax)
    ax.axhline(0, color=COLORS["random"], linewidth=1.2, label="random (reference)")
    lv = [c["level"] for c in res["per_level"]]
    span = (max(lv) - min(lv)) or 1.0
    ms = [m for m in res["methods"] if m != "random"]
    for j, m in enumerate(ms):
        pts = [(c["level"], c["gap_vs_random"][m]) for c in res["per_level"] if m in c["gap_vs_random"]]
        if not pts:
            continue
        x = [(lvl + (j - (len(ms) - 1) / 2) * 0.008 * span) * 100 for lvl, _ in pts]
        y = [g["mean"] for _, g in pts]
        lo = [g["mean"] - g["ci95_lo"] if g["ci95_lo"] is not None else 0 for _, g in pts]
        hi = [g["ci95_hi"] - g["mean"] if g["ci95_hi"] is not None else 0 for _, g in pts]
        lab = _legend_label(res, m)
        ax.errorbar(x, y, yerr=[lo, hi], color=COLORS.get(m, INK), marker=MARKERS.get(m, "o"), markersize=6,
                    linewidth=2, capsize=3, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1,
                    label=lab, linestyle=":" if "NOT independent" in lab else "-")
    ax.set_xticks([x * 100 for x in lv])
    ax.set_xticklabels([f"{round(x * 100)}%" for x in lv])
    ax.set_xlabel("pool episodes corrupted", color=INK)
    ax.set_ylabel(f"method − random, rollout L1 at h={res['horizon']} (below 0 = better)", color=INK)
    ax.set_title(f"Seed-paired gap vs random, mean and 95% t-interval (keep {round(res['keep'] * 100)}%){subtitle}",
                 color=INK, fontsize=10.5, loc="left")
    rep.legend_below(fig, ax, len(ax.get_legend_handles_labels()[1]), fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_detection(res: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    rep._style(ax)
    cells = [c for c in res["per_level"] if c.get("detection")]
    types = sorted({t for c in cells for t in c["detection"]["counts_by_type"]})
    ax.axhline(0.5, color=AXIS_GRAY, linestyle=":", linewidth=1.2, label="chance (0.5)")
    drawn = False
    for t in ["overall"] + types:
        pts = [(c["level"], c["detection"]["surprise_auroc"].get(t)) for c in cells]
        pts = [(x, y) for x, y in pts if y is not None]
        if not pts:
            continue
        drawn = True
        color = INK if t == "overall" else rep.type_color(t, types)
        ax.plot([x * 100 for x, _ in pts], [y for _, y in pts], color=color, marker="o", markersize=5,
                linewidth=2.4 if t == "overall" else 1.8, linestyle="--" if t == "overall" else "-",
                label="all corrupted vs clean" if t == "overall" else f"{t} vs clean")
    if not drawn:
        ax.text(0.5, 0.5, "no corruption ground truth in these runs", transform=ax.transAxes, ha="center",
                color=INK)
    lv = [c["level"] for c in res["per_level"]]
    ax.set_xticks([x * 100 for x in lv])
    ax.set_xticklabels([f"{round(x * 100)}%" for x in lv])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("pool episodes corrupted", color=INK)
    ax.set_ylabel("AUROC of out-of-fold surprise", color=INK)
    ax.set_title("Does surprise rank planted corruption above clean episodes?", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)



def run(dirs: list[Path], keep: float, horizon: int, out: Path, levels: list[float] | None = None,
        split_key: str = "test_all") -> dict:
    exps = [load_experiment(d) for d in dirs]
    if levels is None:
        levels = [float((e["report"].get("corruption") or {}).get("level") or 0.0) for e in exps]
    if len(levels) != len(exps):
        raise ValueError("--levels must give one level per --runs dir")
    if len(set(levels)) != len(levels):
        raise ValueError(f"duplicate corruption levels {levels}; pass --levels")
    ref = exps[0]["split"]
    for e in exps[1:]:
        if sorted(e["split"]["test"]) != sorted(ref["test"]) or sorted(e["split"]["pool"]) != sorted(ref["pool"]):
            raise ValueError(f"{e['dir']} uses a different split from {exps[0]['dir']}; rerun with the same --split")

    def cfg(e):  # what must match across levels: training config and selection knobs
        c = e["report"].get("config", {})
        train = {k: v for k, v in (c.get("train") or {}).items() if k != "corruption_sha"}
        return {"train": train, "selection": c.get("selection"), "folds": c.get("folds")}
    for e in exps[1:]:
        if cfg(e) != cfg(exps[0]):
            raise ValueError(f"{e['dir']} was run with a different training/selection config from {exps[0]['dir']}")
    order = sorted(range(len(exps)), key=lambda i: levels[i])
    exps, levels = [exps[i] for i in order], [levels[i] for i in order]
    res = collect(exps, levels, keep, horizon, split_key)
    res["n_test"] = len(ref["test"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_seeds = max(c["methods"][m]["n"] for c in res["per_level"] for m in c["methods"])
    sub = f"\n(test n={res['n_test']}, {n_seeds} seeds, mean ± 1 sd)"
    plot_dose(res, out / "dose_response.png", sub)
    plot_gap(res, out / "dose_response_gap.png", f"\n(test n={res['n_test']}, {n_seeds} seeds)")
    plot_detection(res, out / "detection.png")
    res["figures"] = ["dose_response.png", "dose_response_gap.png", "detection.png"]
    (out / "dose_response.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="experiment output dirs, one per level")
    p.add_argument("--keep", type=float, default=0.4)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--levels", type=float, nargs="+", default=None,
                   help="override levels (default: report.json corruption.level, 0 if none)")
    p.add_argument("--split-key", default="test_all", choices=["test_all", "test_clean"])
    p.add_argument("--out", type=Path, default=Path("figures"))
    a = p.parse_args()
    res = run(a.runs, a.keep, a.horizon, a.out, a.levels, a.split_key)
    for c in res["per_level"]:
        gaps = "  ".join(f"{m}-random={g['mean']:+.4f}" for m, g in c["gap_vs_random"].items() if g["n"])
        print(f"level {c['level']:.2f}: {gaps}")
    print(f"wrote {a.out / 'dose_response.json'} and 3 charts")


if __name__ == "__main__":
    main()
