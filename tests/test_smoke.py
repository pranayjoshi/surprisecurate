"""Synthetic checks: no GPU, no downloads. CPU only, small sizes, whole file well under a minute."""
import json
import math
import random
import shutil

import pytest
import torch

from surprisecurate import dose_response
from surprisecurate.data import WindowBank, episode_ids, fit_norm, load_cache, make_split, read_split, write_split
from surprisecurate.experiment import load_corruption, resolve_split, run_experiment
from surprisecurate.report import auroc, precision_at_k
from surprisecurate.planner import cem_plan
from surprisecurate.predictor import LatentPredictor, load_checkpoint, save_checkpoint
from surprisecurate.rules import rule_flags
from surprisecurate.surprise import (METHODS, build_subsets, check_oof, episode_surprise, mean_pairwise_jaccard,
                                     out_of_fold_scores)
from surprisecurate.synthetic import make_synthetic_cache
from surprisecurate.train import train_predictor

SMALL = dict(hidden=64, batch_size=64, device="cpu")


@pytest.fixture(scope="module")
def small_cache(tmp_path_factory):
    """24 episodes: 4 broken in ways only a dynamics model can see, plus rule-catchable ones."""
    d = tmp_path_factory.mktemp("cache")
    kinds = ["normal"] * 24
    for i, k in zip([3, 7, 12, 18, 5, 9, 15, 21], ["noisy_latent", "noisy_latent", "desync", "desync",
                                                   "action_nan", "static", "frozen_cam", "action_spike"]):
        kinds[i] = k
    make_synthetic_cache(d, T=60, D=32, A=6, seed=1, kinds=kinds)
    return d, {f"ep_{i:05d}": k for i, k in enumerate(kinds)}


def test_cache_contract(small_cache):
    d, kinds = small_cache
    raw = torch.load(d / "ep_00000.pt", weights_only=True)
    assert raw["z"].dtype == torch.float16 and raw["z"].ndim == 2
    assert raw["a"].dtype == torch.float32 and raw["a"].shape[1] == 6
    assert raw["thumbs"].dtype == torch.uint8 and tuple(raw["thumbs"].shape) == (6, 128, 128, 3)
    for k in ("repo_id", "episode_index", "fps", "stride", "frame_index", "camera_key", "task"):
        assert k in raw["meta"]
    assert json.loads((d / "manifest.json").read_text())["n_episodes"] == len(kinds)
    assert len(load_cache(d)) == len(kinds)


def test_split_is_seeded_disjoint_and_complete():
    ids = [f"ep_{i:05d}" for i in range(50)]
    a, b = make_split(ids, 0.2, 0), make_split(list(reversed(ids)), 0.2, 0)
    assert a == b
    assert len(a["test"]) == 10 and not set(a["test"]) & set(a["pool"])
    assert sorted(a["test"] + a["pool"]) == ids
    assert make_split(ids, 0.2, 1)["test"] != a["test"]


def test_oof_bookkeeping_and_broken_episodes_rank_top(small_cache):
    d, kinds = small_cache
    eps = load_cache(d)
    res = out_of_fold_scores(eps, folds=4, steps=300, **SMALL)
    check_oof(res["folds"], [e["id"] for e in eps])
    for r in res["folds"]:  # the ids each fold model *actually* trained on never include what it scored
        assert not set(r["train_ids"]) & set(r["scored_ids"])
        assert {res["fold_of"][i] for i in r["scored_ids"]} == {r["fold"]}
        assert r["fold"] not in {res["fold_of"][i] for i in r["train_ids"]}
    scores = res["scores"]
    # corrupt latent stream and NaN actions must rank top; desync is too subtle to assert at this tiny scale
    broken = {i for i, k in kinds.items() if k in ("noisy_latent", "action_nan")}
    top = sorted(scores, key=scores.get, reverse=True)[:len(broken)]
    assert set(top) == broken, [(i, kinds[i], scores[i]) for i in top]
    assert math.isinf(scores["ep_00005"])  # NaN actions -> maximal surprise


def test_scoring_refuses_training_episodes(small_cache):
    d, _ = small_cache
    eps = load_cache(d)[:6]
    m = train_predictor(eps, steps=5, log=False, **SMALL)
    with pytest.raises(AssertionError):
        episode_surprise(m, eps[0])


def test_rules_flag_cheap_failures_only(small_cache):
    d, kinds = small_cache
    eps = load_cache(d)
    reasons = rule_flags(eps, eps)["reasons"]
    for i, k in kinds.items():
        if k in ("action_nan", "static", "frozen_cam", "action_spike"):
            assert reasons[i], (i, k)
        if k in ("normal", "desync"):
            assert not reasons[i], (i, k, reasons[i])


def test_subsets_exact_size():
    rng = random.Random(0)
    ids = [f"ep_{i:05d}" for i in range(83)]
    scores = {i: rng.random() for i in ids}
    scores[ids[0]] = math.inf
    flags = {i: rng.random() < 0.3 for i in ids}
    for keep in (0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0):
        for seed in range(3):
            for fl in (flags, None, {i: True for i in ids}):
                subs = build_subsets(scores, keep, fl, seed=seed, low_keep=0.0)
                n = max(1, round(keep * len(ids)))
                for m in METHODS:
                    assert len(subs[m]) == n and len(set(subs[m])) == n and set(subs[m]) <= set(ids), (m, keep)
                assert subs["full"] == sorted(ids)
    # the surprise rules drop the extreme top and flagged episodes when they can
    subs = build_subsets(scores, 0.4, flags, seed=0, with_detail=True)
    for m in ("surprise", "surprise_only", "surprise_topk"):
        assert ids[0] not in subs[m], m
    assert not any(flags[i] for i in subs["surprise"]) and not any(flags[i] for i in subs["surprise_topk"])


def test_sampled_surprise_differs_across_seeds_and_prefers_high():
    rng = random.Random(1)
    ids = [f"ep_{i:05d}" for i in range(80)]
    scores = {i: rng.gauss(0.135, 0.006) for i in ids}
    rank = {i: r for r, i in enumerate(sorted(ids, key=scores.get))}
    for keep in (0.2, 0.4, 0.6):
        subs = [build_subsets(scores, keep, None, seed=s) for s in range(5)]
        j = {m: mean_pairwise_jaccard([x[m] for x in subs]) for m in ("random", "surprise", "surprise_topk")}
        assert j["surprise_topk"] == 1.0  # the deterministic ablation: same subset every seed
        assert j["random"] < j["surprise"] < 0.9, (keep, j)
        assert len({tuple(sorted(x["surprise"])) for x in subs}) == 5
        mean_rank = sum(rank[i] for x in subs for i in x["surprise"]) / sum(len(x["surprise"]) for x in subs)
        assert mean_rank > 0.55 * len(ids), (keep, mean_rank)  # prefers the middle-high band
        # same keys with and without flags: with no flags the two rules pick identical subsets
        assert all(x["surprise"] == x["surprise_only"] for x in subs)


def test_auroc_and_precision_at_k():
    assert auroc([3, 2, 1, 0], [True, True, False, False]) == 1.0
    assert auroc([0, 1, 2, 3], [True, True, False, False]) == 0.0
    assert auroc([1, 1], [True, False]) == 0.5
    assert auroc([math.inf, 1.0, 2.0], [True, False, False]) == 1.0
    assert auroc([1.0], [True]) is None
    assert precision_at_k({"a": 3, "b": 2, "c": 1, "d": 0}, {"a", "c"}) == 0.5


def test_window_bank_skips_nonfinite():
    z = torch.randn(20, 8)
    a = torch.randn(20, 3)
    a[10, 1] = float("nan")
    ep = {"id": "x", "z": z, "a": a}
    bank = WindowBank([ep], 4, fit_norm([ep]))
    s = bank.starts.tolist()
    assert all(not (t <= 10 <= t + 4) for t in s) and len(s) == 16 - 5
    z0, acts, tgt = bank.batch(torch.arange(len(bank)))
    assert torch.isfinite(acts).all() and acts.shape == (len(bank), 4, 3)


def test_checkpoint_roundtrip_weights_only(tmp_path):
    m = LatentPredictor(8, 3, hidden=16)
    m.set_norm({"z_mean": torch.ones(8), "z_std": 2 * torch.ones(8), "a_mean": torch.zeros(3),
                "a_std": torch.ones(3)})
    save_checkpoint(m, tmp_path / "m.pt", subset="random", n_episodes=3, train_ids=["ep_00001"])
    m2, ck = load_checkpoint(tmp_path / "m.pt")
    z, a = torch.randn(4, 8), torch.randn(4, 3)
    assert torch.allclose(m.eval().step(z, a), m2.step(z, a))
    assert ck["train_ids"] == ["ep_00001"]


def test_planner_shapes():
    m = LatentPredictor(16, 3, hidden=32)
    plan = cem_plan(m, torch.zeros(1, 16), torch.ones(16), horizon=5, samples=64, elites=8, iters=2)
    assert plan.shape == (5, 3)


def test_experiment_end_to_end_no_test_leak(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "results"
    make_synthetic_cache(cache, n_eps=30, T=40, D=16, A=6, seed=2)
    rep = run_experiment(cache, out, fractions=(0.4, 0.8), seeds=2, folds=3, steps=60, hidden=32,
                         batch_size=64, eval_every=20, device="cpu", chart_horizon=4, eval_horizon=8, log=False)
    for f in ("split.json", "flags.json", "scores.json", "subsets_keep0.40.json", "subsets_keep0.80.json",
              "subsets_full.json", "report.json", "data_kept_vs_rollout_error.png", "rollout_error_vs_horizon.png",
              "gallery_dropped.png", "gallery_kept_top.png"):
        assert (out / f).exists() and (out / f).stat().st_size > 0, f

    split = read_split(out / "split.json", cache)
    test = set(split["test"])
    assert test and sorted(test | set(split["pool"])) == episode_ids(cache)
    sc = json.loads((out / "scores.json").read_text())
    assert not test & set(sc["scores"])
    for r in sc["folds"]:
        assert not test & set(r["train_ids"]) and not test & set(r["scored_ids"])
        assert not set(r["train_ids"]) & set(r["scored_ids"])
    for f in ("subsets_keep0.40.json", "subsets_keep0.80.json"):
        doc = json.loads((out / f).read_text())
        for subs in doc["seeds"].values():
            sizes = {len(v) for v in subs.values()}
            assert sizes == {doc["n_keep"]}
            for ids in subs.values():
                assert not test & set(ids)
    runs = list((out / "runs").glob("*.json"))
    assert len(runs) == 2 * 2 * len(METHODS) + 2
    for p in runs:
        r = json.loads(p.read_text())
        assert not test & set(r["train_ids"]), p.name
        assert r["test_all"]["n_episodes"] == len(test)
    res = rep["results"]
    for m in METHODS:
        assert set(res[m]) == {"0.40", "0.80"} and res[m]["0.40"]["n_seeds"] == 2
        assert len(res[m]["0.40"]["test_all.rollout_l1.mean"]) == 8
    assert res["full"]["1.00"]["n_train_episodes"] == len(split["pool"])

    # resumable: a second call trains nothing
    rep2 = run_experiment(cache, out, fractions=(0.4, 0.8), seeds=2, folds=3, steps=60, hidden=32,
                          batch_size=64, eval_every=20, device="cpu", chart_horizon=4, eval_horizon=8, log=False)
    assert rep2["timing"]["sweep_runs_trained"] == 0 and "scores_s" not in rep2["timing"]


# ----------------------------------------------------------------------------- shared split + ground truth

TYPE_OF_KIND = {"noisy_latent": "swapped_clip", "desync": "mismatched_actions", "frozen_cam": "frozen_camera"}


def test_split_reuse_rejects_mismatched_cache(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    make_synthetic_cache(a, n_eps=10, T=30, D=8, A=6, seed=0, kinds=["normal"] * 10)
    make_synthetic_cache(b, n_eps=12, T=30, D=8, A=6, seed=0, kinds=["normal"] * 12)
    split_path = tmp_path / "split.json"
    write_split(make_split(episode_ids(a), 0.2, 0), split_path)
    with pytest.raises(ValueError, match="does not match"):
        run_experiment(b, tmp_path / "out_b", split_path=split_path, log=False)
    # an out dir made with another split is refused too
    out = tmp_path / "out_a"
    assert resolve_split(a, out, split_path, 0.2, 0)["test"] == read_split(split_path)["test"]
    other = tmp_path / "other.json"
    write_split(make_split(episode_ids(a), 0.2, 7), other)
    with pytest.raises(ValueError, match="differs"):
        resolve_split(a, out, other, 0.2, 0)
    # corruption.json may only name POOL episodes
    split = read_split(split_path)
    (a / "corruption.json").write_text(json.dumps(
        {"level": 0.1, "split": str(split_path), "seed": 0, "episodes": {split["test"][0]: {"type": "swapped_clip"}}}))
    with pytest.raises(AssertionError, match="TEST"):
        load_corruption(a, split)


def test_corruption_bookkeeping_and_dose_response(tmp_path):
    kinds = ["normal"] * 30
    for i, k in zip(range(2, 30, 3), ["noisy_latent", "desync", "frozen_cam"] * 4):
        kinds[i] = k
    base = tmp_path / "base"
    make_synthetic_cache(base, n_eps=30, T=40, D=16, A=6, seed=3, kinds=kinds)
    split_path = tmp_path / "split.json"
    split = make_split(episode_ids(base), 0.2, 0)
    write_split(split, split_path)
    planted = [i for i in split["pool"] if kinds[int(i[3:])] != "normal"]
    assert len(planted) >= 4
    dirs = []
    for level, n in ((0.0, 0), (0.1, len(planted) // 2), (0.2, len(planted))):
        cache = tmp_path / f"cache_p{int(level * 100):02d}"
        shutil.copytree(base, cache)
        truth = {i: TYPE_OF_KIND[kinds[int(i[3:])]] for i in planted[:n]}
        # p00 as corrupt.py writes it: a corruption.json with no episodes
        (cache / "corruption.json").write_text(json.dumps(
            {"level": level, "split": str(split_path), "seed": 0,
             "episodes": {i: {"type": t, "params": {}} for i, t in truth.items()}}))
        out = tmp_path / f"res_p{int(level * 100):02d}"
        rep = run_experiment(cache, out, fractions=(0.5,), seeds=2, methods=("random", "surprise", "surprise_only"),
                             folds=2, steps=30, hidden=32, batch_size=64, eval_every=10, device="cpu",
                             chart_horizon=4, eval_horizon=6, log=False, split_path=split_path)
        dirs.append(out)
        assert json.loads((out / "split.json").read_text())["test"] == split["test"]
        runs = [json.loads(p.read_text()) for p in (out / "runs").glob("*.json")]
        if level == 0:
            assert rep["corruption"]["n_corrupt_pool"] == 0 and rep["detection"]["n_corrupt"] == 0
            assert rep["detection"]["surprise"]["overall"]["auroc"] is None
            assert all(r["n_corrupt_train"] == 0 for r in runs)
            continue
        assert rep["corruption"]["n_corrupt_pool"] == n
        for r in runs:  # per-run counts match a recount from the recorded training ids
            by = {}
            for i in r["train_ids"]:
                if i in truth:
                    by[truth[i]] = by.get(truth[i], 0) + 1
            assert r["n_corrupt_train"] == sum(by.values()) and r["corrupt_train_by_type"] == by, r["name"]
        det = rep["detection"]
        assert det["n_corrupt"] == n and sum(det["counts_by_type"].values()) == n
        assert 0 <= det["surprise"]["overall"]["auroc"] <= 1 and det["surprise"]["overall"]["k"] == n
        for t, blk in det["surprise"]["by_type"].items():
            assert blk["n"] == det["counts_by_type"][t] and 0 <= blk["auroc"] <= 1
        assert 0 <= det["rules"]["overall"]["recall"] <= 1
        subs = json.loads((out / "subsets_keep0.50.json").read_text())
        for m in ("random", "surprise", "surprise_only"):
            cell = det["dropped"][m]["0.50"]
            for s, frac in zip(cell["seeds"], cell["frac_corrupt_dropped.per_seed"]):
                kept = set(subs["seeds"][str(s)][m]) & set(truth)
                assert frac == pytest.approx(1 - len(kept) / n)
        assert det["dropped"]["full"]["1.00"]["frac_corrupt_dropped.mean"] == 0
        # surprise_only is marked as reused exactly when its subset equals surprise's for that seed
        cell = rep["results"]["surprise_only"]["0.50"]
        same = [subs["seeds"][str(s)]["surprise_only"] == subs["seeds"][str(s)]["surprise"] for s in range(2)]
        assert cell["n_reused"] == sum(same) and cell["independent"] == (not any(same))
        assert all(k.startswith("surprise_only") for k in rep["reused_runs"])
        assert len(rep["reused_runs"]) == sum(same)

    fig = tmp_path / "figures"
    res = dose_response.run(list(reversed(dirs)), keep=0.5, horizon=4, out=fig)
    for f in ("dose_response.png", "dose_response_gap.png", "detection.png", "dose_response.json"):
        assert (fig / f).exists() and (fig / f).stat().st_size > 0, f
    assert res["levels"] == [0.0, 0.1, 0.2]
    assert all(res["random_subset_identical_across_levels"].values())
    for c in res["per_level"]:
        assert c["methods"]["full"]["n"] == 2
        g, a, b = c["gap_vs_random"]["surprise"], c["methods"]["surprise"], c["methods"]["random"]
        assert g["diffs"] == pytest.approx([x - y for x, y in zip(a["values"], b["values"])])
        assert g["ci95_lo"] <= g["mean"] <= g["ci95_hi"]
    assert res["per_level"][0]["detection"]["surprise_auroc"]["overall"] is None
    assert "swapped_clip" in res["per_level"][2]["detection"]["surprise_auroc"]
    with pytest.raises(ValueError, match="no runs at keep"):
        dose_response.run(dirs, keep=0.4, horizon=4, out=fig)
