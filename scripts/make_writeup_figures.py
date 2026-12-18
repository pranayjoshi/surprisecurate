"""Collect the write-up figures into figures/ and derive the few numbers the write-up quotes that no
experiment output states directly. Reads finished results only; trains nothing.

    .venv/bin/python scripts/make_writeup_figures.py

Needs results_p00 ... results_p40, results_real_teleop, cache_planted/p*/corruption.json (all git-ignored; see README "Reproduce"), and the committed
data/real_teleop_physlint_flags.json and data/real_teleop_own_scan_top_camera.json. Writes:

    figures/clean_data_kept_vs_rollout_error.png        copy of results_p00/data_kept_vs_rollout_error.png
    figures/real_teleop_data_kept_vs_rollout_error.png  copy of results_real_teleop/data_kept_vs_rollout_error.png
    figures/planted40_gallery_dropped.png               results_p40/gallery_dropped.png, palette-reduced
    figures/real_teleop_gallery_dropped.png             results_real_teleop/gallery_dropped.png, palette-reduced
    figures/planning_clean.png                          copy of results_p00/plan_vs_data_kept.png
    figures/real_teleop_surprise_vs_pixel_scan.png      new: OOF surprise vs an independent pixel scan
    figures/writeup_numbers.json                        the derived numbers below
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surprisecurate.report import AXIS, GRID, INK  # noqa: E402

FIG = ROOT / "figures"
DATA = ROOT / "data"


def load(p):
    return json.loads((ROOT / p).read_text())


def copy(src: str, dst: str) -> None:
    shutil.copyfile(ROOT / src, FIG / dst)


def shrink(src: str, dst: str, colors: int = 128) -> None:
    """Palette-reduce a thumbnail gallery so the repo stays small; text stays sharp."""
    im = Image.open(ROOT / src).convert("RGB")
    im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        FIG / dst, optimize=True)


def ranks_desc(d: dict[str, float]) -> dict[str, int]:
    return {k: i for i, (k, _) in enumerate(sorted(d.items(), key=lambda kv: -kv[1]), 1)}


def spearman(x: list[float], y: list[float]) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def real_teleop(out: dict) -> None:
    scores = load("results_real_teleop/scores.json")["scores"]
    split = load("results_real_teleop/split.json")
    test = set(split["test"])
    scan_all = {f"ep_{int(k):05d}": v["still_while_moving_frac"]
                for k, v in json.loads((DATA / "real_teleop_own_scan_top_camera.json").read_text()).items()}
    physlint = {k for k, v in json.loads((DATA / "real_teleop_physlint_flags.json").read_text()).items() if v}
    pool = sorted(scores)
    assert not (set(pool) & test)
    scan_pool = {k: scan_all[k] for k in pool}
    s_rank, p_rank = ranks_desc(scores), ranks_desc(scan_pool)
    rho = spearman([scores[k] for k in pool], [scan_pool[k] for k in pool])
    flagged_ranks = sorted(s_rank[k] for k in physlint if k in s_rank)
    out["real_teleop"] = {
        "n_pool": len(pool),
        "surprise_top5": [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:5]],
        "pixel_scan_top5_all_episodes": [k for k, _ in sorted(scan_all.items(), key=lambda kv: -kv[1])[:5]],
        "pixel_scan_top3_pool": [k for k, _ in sorted(scan_pool.items(), key=lambda kv: -kv[1])[:3]],
        "pixel_scan_metric": "still_while_moving_frac: share of frames with commanded motion > 0.5 deg/frame "
                             "whose top-camera image did not change (own_scan_top_camera.json)",
        "spearman_surprise_vs_pixel_scan_pool": rho,
        "surprise_rank": {k: s_rank[k] for k in ("ep_00003", "ep_00047", "ep_00015", "ep_00024")},
        "pixel_scan_rank_pool": {k: p_rank[k] for k in ("ep_00003", "ep_00047", "ep_00015", "ep_00024")},
        "ep_00006_in_test": "ep_00006" in test,
        "physlint_top_frozen_flagged_in_pool": len(flagged_ranks),
        "physlint_flagged_surprise_ranks": flagged_ranks,
        "physlint_flagged_median_surprise_rank": float(np.median(flagged_ranks)),
    }

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    for k in pool:
        flagged = k in physlint
        ax.scatter(100 * scan_pool[k], scores[k], s=46 if flagged else 40,
                   marker="s" if flagged else "o", facecolor="white" if flagged else "#257de0",
                   edgecolor="#257de0", linewidth=1.6, zorder=3)
    for k, dx, dy in (("ep_00003", -6, 6), ("ep_00047", 6, -2), ("ep_00015", -6, -12), ("ep_00024", 6, -4)):
        ax.annotate(f"{k.replace('ep_000', 'ep ')} (#{s_rank[k]})", (100 * scan_pool[k], scores[k]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="right" if dx < 0 else "left")
    ax.scatter([], [], marker="o", facecolor="#257de0", edgecolor="#257de0", label="not flagged by Physlint")
    ax.scatter([], [], marker="s", facecolor="white", edgecolor="#257de0", linewidth=1.6,
               label="Physlint 0.5.0 top-camera freeze warning")
    ax.set_xlabel("moving frames where the top-camera image did not change (%)\n(pixel scan, done before scoring)",
                  fontsize=9.5, color=INK)
    ax.set_ylabel("out-of-fold surprise (one-step latent L1)", fontsize=9.5, color=INK)
    ax.set_title(f"Real teleop data, 40 pool episodes: surprise vs pixel scan (Spearman {rho:.2f})",
                 fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "real_teleop_surprise_vs_pixel_scan.png")
    plt.close(fig)


def real_teleop_gaps(out: dict, horizon: int = 8) -> None:
    """Seed-paired method - random gaps at every keep fraction on the real data (test_all and test_clean),
    mean and 95% t-interval over the 5 seeds; the same statistic dose_response.py uses on the planted runs."""
    t975 = {2: 4.303, 3: 3.182, 4: 2.776}
    runs = load("results_real_teleop/report.json")["runs"]
    val = {(r["method"], r["keep"], r["seed"], k): r[k]["rollout_l1"][horizon - 1]
           for r in runs for k in ("test_all", "test_clean")}
    res = {}
    for split in ("test_all", "test_clean"):
        for keep in (0.2, 0.4, 0.6, 0.8):
            for m in ("rules", "surprise", "surprise_topk", "surprise_only"):
                d = [val[(m, keep, s, split)] - val[("random", keep, s, split)] for s in range(5)
                     if (m, keep, s, split) in val and ("random", keep, s, split) in val]
                mu, sd = float(np.mean(d)), float(np.std(d, ddof=1))
                hw = t975[len(d) - 1] * sd / np.sqrt(len(d))
                res[f"{split}/keep{keep:.2f}/{m}"] = {"n": len(d), "mean": mu, "ci95": [mu - hw, mu + hw]}
    out["real_teleop_gap_vs_random_h8"] = res
    out["real_teleop_any_gap_ci_excludes_zero"] = [k for k, v in res.items() if v["ci95"][0] > 0 or v["ci95"][1] < 0]


def planted(out: dict) -> None:
    """Where the planted episodes fall in the surprise bands of the selection rule."""
    rows = {}
    for lv in ("p10", "p20", "p40"):
        rep = load(f"results_{lv}/report.json")
        sel = rep["config"]["selection"]
        scores = load(f"results_{lv}/scores.json")["scores"]
        truth = load(f"cache_planted/{lv}/corruption.json")["episodes"]
        vals = np.array(list(scores.values()))
        lo, hi = np.quantile(vals, sel["low_q"]), np.quantile(vals, 1 - sel["drop_top"])
        by_type = {}
        for t in ("frozen_camera", "mismatched_actions", "swapped_clip"):
            ids = [k for k, v in truth.items() if v["type"] == t]
            by_type[t] = {"n": len(ids), "in_boring_band": int(sum(scores[i] <= lo for i in ids)),
                          "in_dropped_top": int(sum(scores[i] >= hi for i in ids))}
        kept = {m: rep["detection"]["dropped"][m]["0.40"]["n_corrupt_kept.per_seed"]
                for m in ("random", "rules", "surprise", "surprise_topk", "surprise_only")}
        rows[lv] = {"bands": by_type, "n_corrupt_kept_keep0.40": kept,
                    "n_corrupt_kept_keep0.40_mean": {m: float(np.mean(v)) for m, v in kept.items()}}
    out["planted"] = rows


def main() -> None:
    FIG.mkdir(exist_ok=True)
    copy("results_p00/data_kept_vs_rollout_error.png", "clean_data_kept_vs_rollout_error.png")
    copy("results_real_teleop/data_kept_vs_rollout_error.png", "real_teleop_data_kept_vs_rollout_error.png")
    copy("results_p00/plan_vs_data_kept.png", "planning_clean.png")
    shrink("results_p40/gallery_dropped.png", "planted40_gallery_dropped.png")
    shrink("results_real_teleop/gallery_dropped.png", "real_teleop_gallery_dropped.png")
    out: dict = {"made_by": "scripts/make_writeup_figures.py"}
    real_teleop(out)
    real_teleop_gaps(out)
    planted(out)
    (FIG / "writeup_numbers.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["real_teleop_gap_vs_random_h8"], indent=0))
    print("CI excludes zero:", out["real_teleop_any_gap_ci_excludes_zero"])


if __name__ == "__main__":
    main()
