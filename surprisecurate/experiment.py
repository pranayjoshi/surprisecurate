"""v1 offline experiment, one entry point: split -> rule flags -> OOF surprise -> subsets -> sweep -> report -> charts.

    python -m surprisecurate.experiment --cache cache/ --out results/
    python -m surprisecurate.experiment --cache cache_p20/ --split results/split.json --out results_p20/

--split PATH shares one canonical split across experiments (e.g. corruption levels): its pool/test ids
must match the cache exactly, and it is copied to out/split.json. If the cache dir holds corruption.json
({"level", "split", "seed", "episodes": {id: {"type", "params"}}}, pool episodes only), every run records
how many of its training episodes are corrupted, by type, and report.json gets a "detection" section
(OOF surprise AUROC / precision@k and rule-flag precision / recall vs the ground truth, and the fraction
of corrupted episodes each method dropped).

Resumable: split.json is reused (and checked against the cache); scores.json is reused when its scoring
config and pool match; each sweep run is a file in out/runs/ reused when its training config and
training ids match. Delete a file to redo that piece.

Leakage guards: TEST (split.json) is never scored, selected from or trained on. Asserted on the scores,
every subset and every run's recorded training ids. OOF folds are checked by `check_oof`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from . import report as rep
from .data import (assert_no_test, episode_ids, fit_norm, load_cache, load_or_make_split, load_thumbs,
                   pick_device, read_split, write_split)
from .evaluate import CopyLast, evaluate_model
from .predictor import save_checkpoint
from .rules import RuleConfig, flagged, merge_external, rule_flags
from .surprise import METHODS, build_subsets, check_oof, mean_pairwise_jaccard, out_of_fold_scores
from .train import train_predictor


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _same_split(a: dict, b: dict) -> bool:
    return sorted(a["pool"]) == sorted(b["pool"]) and sorted(a["test"]) == sorted(b["test"])


def resolve_split(cache: Path, out: Path, split_path: Path | None, test_frac: float, split_seed: int) -> dict:
    """out/split.json, made if missing; or the shared --split file (checked against the cache and copied)."""
    own = out / "split.json"
    if split_path is None:
        return load_or_make_split(own, cache, test_frac, split_seed)
    split = read_split(split_path, cache)  # ValueError if its ids are not exactly the cache's episodes
    if own.exists() and Path(own).resolve() != Path(split_path).resolve():
        if not _same_split(read_split(own), split):
            raise ValueError(f"{own} differs from --split {split_path}; this out dir was made with another "
                             f"split. Use a fresh --out.")
    elif not own.exists():
        write_split(split, own)
    return split


def load_corruption(cache: Path, split: dict) -> dict | None:
    """Ground truth from cache/corruption.json, checked: known ids only, POOL only, same split."""
    path = Path(cache) / "corruption.json"
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    eps = doc.get("episodes") or {}
    have = set(episode_ids(cache))
    unknown = sorted(set(eps) - have)
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} episodes not in the cache, e.g. {unknown[:3]}")
    assert_no_test(eps, split, f"{path} (TEST must stay clean)")
    check = "no split named"
    if doc.get("split"):
        cands = [Path(doc["split"]), Path(cache) / doc["split"], Path(cache).parent / doc["split"]]
        found = next((c for c in cands if c.exists()), None)
        if found is None:
            check = f"not found: {doc['split']}"
        elif not _same_split(read_split(found), split):
            raise ValueError(f"{path} was made for split {found}, which differs from the split used here")
        else:
            check = f"matches {found}"
    types = {i: (e.get("type") if isinstance(e, dict) else str(e)) or "unknown" for i, e in eps.items()}
    return {"path": str(path), "level": doc.get("level"), "seed": doc.get("seed"), "split": doc.get("split"),
            "split_check": check, "types": types, "sha": _sha(doc)}


def corrupt_counts(ids, truth: dict[str, str]) -> dict:
    by: dict[str, int] = {}
    for i in ids:
        if i in truth:
            by[truth[i]] = by.get(truth[i], 0) + 1
    return {"n_corrupt_train": sum(by.values()), "corrupt_train_by_type": dict(sorted(by.items()))}


def run_experiment(cache: Path, out: Path, fractions=(0.2, 0.4, 0.6, 0.8), seeds: int = 5,
                   methods=METHODS, folds: int = 5, test_frac: float = 0.2, split_seed: int = 0,
                   steps: int = 1500, score_steps: int | None = None, hidden: int = 1024, layers: int = 3,
                   batch_size: int = 256, lr: float = 3e-4, train_horizon: int = 4, eval_horizon: int = 16,
                   z_norm: str = "dim", val_frac: float = 0.1, eval_every: int = 50, patience: int = 4,
                   device: str = "auto", drop_top: float = 0.05, low_q: float = 0.30,
                   low_keep: float = 0.25, rule_cfg: RuleConfig | None = None, external_flags: Path | None = None,
                   chart_horizon: int = 8, gallery_keep: float = 0.4, gallery_rows: int = 6,
                   save_ckpts: bool = False, log: bool = True, split_path: Path | None = None,
                   alpha: float = 2.0) -> dict:
    t_start = time.time()
    cache, out = Path(cache), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(exist_ok=True)
    device = pick_device(device)
    fractions = sorted(float(f) for f in fractions)
    methods = list(methods)
    timing: dict[str, float] = {}
    say = print if log else (lambda *a, **k: None)

    # 1. split ---------------------------------------------------------------------------
    split = resolve_split(cache, out, Path(split_path) if split_path else None, test_frac, split_seed)
    pool_ids, test_ids = split["pool"], split["test"]
    corr = load_corruption(cache, split)
    truth = corr["types"] if corr else {}
    if corr:
        say(f"[corruption] {len(truth)}/{len(pool_ids)} pool episodes planted (level {corr['level']}); "
            f"split check: {corr['split_check']}")
    t = time.time()
    pool = load_cache(cache, pool_ids)
    test = load_cache(cache, test_ids)
    timing["load_s"] = time.time() - t
    say(f"[split] pool={len(pool)} test={len(test)}  device={device}")

    # 2. rule flags (thresholds fit on the pool only) ------------------------------------
    flags = rule_flags(pool + test, pool, rule_cfg)
    if external_flags:
        merge_external(flags, json.loads(Path(external_flags).read_text()))
    _write_json(out / "flags.json", flags)
    is_flagged = flagged(flags)
    pool_flags = {i: is_flagged[i] for i in pool_ids}
    test_clean = [e for e in test if not is_flagged[e["id"]]]
    say(f"[rules] flagged {sum(pool_flags.values())}/{len(pool)} pool, "
        f"{len(test) - len(test_clean)}/{len(test)} test episodes")

    # 3. out-of-fold surprise over the POOL only -----------------------------------------
    train_kw = dict(horizon=train_horizon, lr=lr, batch_size=batch_size, hidden=hidden, layers=layers,
                    z_norm=z_norm, val_frac=val_frac, eval_every=eval_every, patience=patience, device=device)
    score_cfg = {"folds": folds, "steps": score_steps or steps, **train_kw, "device": None, "seed": 0}
    if corr:  # a re-planted cache must not reuse stale scores or runs (key absent on clean caches)
        score_cfg["corruption_sha"] = corr["sha"]
    sc = _read_json(out / "scores.json")
    if not (sc and sc.get("config") == score_cfg and sorted(sc["scores"]) == sorted(pool_ids)):
        t = time.time()
        say(f"[scores] {folds}-fold out-of-fold scoring on {len(pool)} pool episodes")
        res = out_of_fold_scores(pool, folds, seed=0, log=False, steps=score_cfg["steps"], **train_kw)
        sc = {"config": score_cfg, "seconds": time.time() - t, **res}
        _write_json(out / "scores.json", sc)
        timing["scores_s"] = sc["seconds"]
    else:
        say("[scores] reusing scores.json")
    check_oof(sc["folds"], pool_ids)
    assert_no_test(sc["scores"], split, "scores.json")
    for r in sc["folds"]:
        assert_no_test(r["train_ids"], split, f"OOF fold {r['fold']} training set")
    scores = {i: float(v) for i, v in sc["scores"].items()}

    # 4. subsets -----------------------------------------------------------------------------
    sub_kw = dict(drop_top=drop_top, low_q=low_q, low_keep=low_keep, alpha=alpha)
    jobs = []  # (method, keep, seed, ids)
    stability = {}
    for f in fractions:
        doc = {"keep": f, "selection": sub_kw, "seeds": {}, "detail": {}}
        for s in range(seeds):
            subs = build_subsets(scores, f, pool_flags, seed=s, with_detail=True, **sub_kw)
            doc["n_keep"] = subs["detail"]["n_keep"]
            doc["detail"][str(s)] = subs.pop("detail")
            subs.pop("full")
            doc["seeds"][str(s)] = {m: subs[m] for m in methods}
            for m in methods:
                assert_no_test(subs[m], split, f"subset {m} keep={f} seed={s}")
                jobs.append((m, f, s, subs[m]))
        # mean pairwise Jaccard of each method's subsets across seeds (1.0 = same subset every seed)
        doc["jaccard_across_seeds"] = {m: mean_pairwise_jaccard([doc["seeds"][str(s)][m] for s in range(seeds)])
                                       for m in methods}
        stability[f"{f:.2f}"] = doc["jaccard_across_seeds"]
        _write_json(out / f"subsets_keep{f:.2f}.json", doc)
    _write_json(out / "subsets_full.json", {"keep": 1.0, "full": sorted(pool_ids)})
    for s in range(seeds):
        jobs.append(("full", 1.0, s, sorted(pool_ids)))

    # 5. sweep -------------------------------------------------------------------------------
    run_cfg = {"steps": steps, **train_kw, "device": None, "eval_horizon": eval_horizon}
    if corr:
        run_cfg["corruption_sha"] = corr["sha"]
    by_id = {e["id"]: e for e in pool}
    z_scale = fit_norm(pool, "dim")["z_std"]  # pool-only reference scale for the "poolnorm" metric
    eval_ids = {"test_all": sorted(test_ids), "test_clean": sorted(e["id"] for e in test_clean)}
    runs, done_by_key = [], {}
    t_sweep, n_trained = time.time(), 0
    for j, (m, f, s, ids) in enumerate(jobs):
        name = f"{m}_keep{f:.2f}_seed{s}"
        path = out / "runs" / f"{name}.json"
        key = (tuple(sorted(ids)), s)
        old = _read_json(path)
        if (old and old.get("train_cfg") == run_cfg and old.get("train_ids") == sorted(ids)
                and old.get("test_ids") == eval_ids):
            old.update(corrupt_counts(old["train_ids"], truth) if corr else {})
            runs.append(old)
            done_by_key.setdefault(key, old)
            continue
        if key in done_by_key:  # identical training set and seed already trained: reuse its numbers
            src = done_by_key[key]
            rec = {**src, "method": m, "keep": f, "seed": s, "name": name,
                   "reused_from": src.get("reused_from") or src.get("name"),
                   "reused_from_method": src.get("reused_from_method") or src.get("method")}
        else:
            t = time.time()
            model = train_predictor([by_id[i] for i in ids], steps=steps, seed=s, log=False, **train_kw)
            assert_no_test(model.train_ids, split, f"run {name}")
            train_s = time.time() - t
            rec = {"name": name, "method": m, "keep": f, "seed": s, "n_train_episodes": len(ids),
                   "train_ids": sorted(model.train_ids), "train_cfg": run_cfg, "train_seconds": train_s,
                   "train_log": model.train_log, "test_ids": eval_ids,
                   "test_all": evaluate_model(model, test, eval_horizon, z_scale),
                   "test_clean": evaluate_model(model, test_clean, eval_horizon, z_scale)}
            rec["eval_seconds"] = time.time() - t - train_s
            if corr:
                rec.update(corrupt_counts(rec["train_ids"], truth))
            if save_ckpts:
                (out / "ckpt").mkdir(exist_ok=True)
                save_checkpoint(model, out / "ckpt" / f"{name}.pt", subset=m, n_episodes=len(ids),
                                train_ids=sorted(model.train_ids), seed=s, keep=f)
            del model
            n_trained += 1
        _write_json(path, rec)
        runs.append(rec)
        done_by_key.setdefault(key, rec)
        e = rec["test_all"]["rollout_l1"]
        say(f"[sweep {j + 1}/{len(jobs)}] {name:<28} n={len(ids):3d}  "
            f"L1@1={e[0]:.4f}  L1@{chart_horizon}={e[chart_horizon - 1]:.4f}  "
            f"({rec.get('train_seconds', 0):.1f}s{', reused' if rec.get('reused_from') else ''})")
    timing["sweep_s"] = time.time() - t_sweep
    timing["sweep_runs_trained"] = n_trained

    # 6. report + charts -----------------------------------------------------------------------
    agg = rep.aggregate(runs)
    copy_last = {"test_all": evaluate_model(CopyLast(), test, eval_horizon, z_scale),
                 "test_clean": evaluate_model(CopyLast(), test_clean, eval_horizon, z_scale)}
    agg_ref = {**agg, "_copy_last": copy_last}
    lvl = f", planted {corr['level']}" if corr and corr.get("level") is not None else ""
    sub = f"  (test n={len(test)}, {seeds} seeds{lvl})"
    rep.plot_data_kept(agg, methods, fractions, chart_horizon, out / "data_kept_vs_rollout_error.png",
                       "test_all", sub)
    rep.plot_horizon(agg_ref, methods, fractions, out / "rollout_error_vs_horizon.png", "test_all", sub)
    if test_clean and len(test_clean) < len(test):
        rep.plot_data_kept(agg, methods, fractions, chart_horizon,
                           out / "data_kept_vs_rollout_error_test_clean.png", "test_clean",
                           f"  (rule-clean test n={len(test_clean)}, {seeds} seeds)")
    galleries = _galleries(cache, out, scores, flags, gallery_keep, fractions, gallery_rows, truth if corr else None)
    detection = None
    if corr:
        detection = rep.detection_report(truth, pool_ids, scores, pool_flags,
                                         [(m, f, s, ids) for m, f, s, ids in jobs])
    reused = {f"{r['method']}_keep{r['keep']:.2f}_seed{r['seed']}": r["reused_from"]
              for r in runs if r.get("reused_from")}

    timing["total_s_this_invocation"] = time.time() - t_start
    trained = [r for r in runs if "train_seconds" in r and not r.get("reused_from")]
    report = {
        "what": "test rollout L1 (raw latent units) of predictors trained on equal-size subsets of the POOL",
        "cache": str(cache),
        "split": {"n_pool": len(pool), "n_test": len(test), "n_test_clean": len(test_clean),
                  "seed": split["seed"], "test_frac": split["test_frac"],
                  "source": str(split_path) if split_path else str(out / "split.json"),
                  "sha": _sha({"pool": sorted(pool_ids), "test": sorted(test_ids)}), "test_ids": sorted(test_ids)},
        "corruption": ({k: v for k, v in corr.items() if k != "types"}
                       | {"n_corrupt_pool": len(truth),
                          "counts_by_type": {t: list(truth.values()).count(t) for t in sorted(set(truth.values()))}}
                       if corr else None),
        "config": {"fractions": fractions, "seeds": seeds, "methods": methods, "folds": folds,
                   "train": run_cfg, "score_steps": score_cfg["steps"], "device": device,
                   "selection": sub_kw, "rules": flags["config"], "chart_horizon": chart_horizon},
        "rules_flagged_pool": sorted(i for i, b in pool_flags.items() if b),
        "rules_flagged_test": sorted(e["id"] for e in test if is_flagged[e["id"]]),
        "scores_summary": _score_summary(scores),
        "results": agg,
        # runs whose (training ids, seed) equal an earlier run's: numbers copied, NOT independent evidence
        "reused_runs": reused,
        "selection_jaccard_across_seeds": stability,
        "detection": detection,
        "reference_copy_last": copy_last,  # z_{t+k} = z_t, no model, no actions
        "timing": {**timing, "scores_seconds_recorded": sc.get("seconds"),
                   "sum_train_seconds_recorded": sum(r["train_seconds"] for r in trained),
                   "mean_train_seconds_per_run": (sum(r["train_seconds"] for r in trained) / len(trained)
                                                  if trained else None)},
        "galleries": galleries,
        "runs": [{k: v for k, v in r.items() if k not in ("train_ids", "test_ids")} for r in runs],
    }
    _write_json(out / "report.json", report)
    say(f"[done] wrote {out / 'report.json'} and charts in {time.time() - t_start:.0f}s")
    return report


def _score_summary(scores: dict[str, float]) -> dict:
    import math
    vals = sorted(v for v in scores.values() if math.isfinite(v))
    q = lambda p: vals[min(len(vals) - 1, int(p * (len(vals) - 1)))] if vals else None  # noqa: E731
    return {"n": len(scores), "n_nonfinite": sum(not math.isfinite(v) for v in scores.values()),
            "min": q(0), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "p95": q(0.95), "max": q(1)}


def _galleries(cache, out, scores, flags, gallery_keep, fractions, n_rows, truth=None) -> dict:
    """Thumbnails of what the surprise rule (with rules, seed 0) dropped and kept at keep=gallery_keep."""
    keep = min(fractions, key=lambda f: abs(f - gallery_keep))
    doc = _read_json(out / f"subsets_keep{keep:.2f}.json")
    det = doc["detail"]["0"]["surprise"]
    kept = doc["seeds"]["0"]["surprise"]
    top = det["dropped_top"][:n_rows]
    boring = det["dropped_boring"][:n_rows]
    kept_top = sorted(kept, key=lambda i: scores[i], reverse=True)[:n_rows]
    thumbs, metas = load_thumbs(cache, list(dict.fromkeys(top + boring + kept_top)))

    def label(i, why):
        r = flags["reasons"].get(i) or []
        idx = metas.get(i, {}).get("episode_index")
        name = f"{i} (episode_index {idx})" if idx is not None else i
        planted = "" if truth is None else (f" | planted: {truth[i]}" if i in truth else " | planted: clean")
        return (f"{name} | surprise {rep.fmt_score(scores[i])} | {why}" + (f" | rules: {','.join(r)}" if r else "")
                + planted)

    rows = ([{"id": i, "label": label(i, f"dropped: extreme top (>= {det['threshold_top']:.4g})")} for i in top]
            + [{"id": i, "label": label(i, "dropped: boring (downsampled)")} for i in boring])
    made = {}
    if rep.plot_gallery(rows, thumbs, out / "gallery_dropped.png",
                        f"Dropped by the surprise rule (keep {int(keep * 100)}%, seed 0): "
                        f"{len(top)} highest-surprise, {len(boring)} downsampled boring"):
        made["gallery_dropped.png"] = [r["id"] for r in rows]
    rows = [{"id": i, "label": label(i, "kept")} for i in kept_top]
    if rep.plot_gallery(rows, thumbs, out / "gallery_kept_top.png",
                        f"Highest-surprise episodes kept by the surprise rule (keep {int(keep * 100)}%, seed 0)"):
        made["gallery_kept_top.png"] = [r["id"] for r in rows]
    if not made:
        print("[gallery] no thumbs in cache; galleries skipped")
    return {"keep": keep, **made}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split", type=Path, default=None,
                   help="shared canonical split (e.g. results/split.json): ids must match the cache; copied to "
                        "out/split.json. Default: out/split.json, made if missing")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1500,
                   help="max optimiser steps per run (same budget for every subset; early stopping may end sooner)")
    p.add_argument("--score-steps", type=int, default=None, help="steps per OOF fold model (default: --steps)")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-horizon", type=int, default=4)
    p.add_argument("--eval-horizon", type=int, default=16)
    p.add_argument("--z-norm", default="dim", choices=["dim", "global", "none"])
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="fraction of each training subset held out for early stopping (0 = fixed steps)")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto = cuda, then mps, then cpu")
    p.add_argument("--drop-top", type=float, default=0.05)
    p.add_argument("--low-q", type=float, default=0.30)
    p.add_argument("--low-keep", type=float, default=0.25)
    p.add_argument("--alpha", type=float, default=2.0,
                   help="sampled surprise rule: weight = rank-percentile ** alpha (0 = uniform; large = top-k)")
    p.add_argument("--rule", action="append", default=[], help="rule override, e.g. --rule spike_k=8")
    p.add_argument("--external-flags", type=Path, default=None, help='json {"ep_00012": true, ...}')
    p.add_argument("--chart-horizon", type=int, default=8)
    p.add_argument("--gallery-keep", type=float, default=0.4)
    p.add_argument("--save-ckpts", action="store_true")
    a = p.parse_args()
    run_experiment(a.cache, a.out, a.fractions, a.seeds, a.methods, a.folds, a.test_frac, a.split_seed,
                   a.steps, a.score_steps, a.hidden, a.layers, a.batch_size, a.lr, a.train_horizon,
                   a.eval_horizon, a.z_norm, a.val_frac, a.eval_every, a.patience, a.device, a.drop_top,
                   a.low_q, a.low_keep,
                   RuleConfig.from_kv(a.rule), a.external_flags, a.chart_horizon, a.gallery_keep,
                   save_ckpts=a.save_ckpts, split_path=a.split, alpha=a.alpha)


if __name__ == "__main__":
    main()
