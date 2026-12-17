"""Synthetic checks: no GPU, no downloads. CPU only, small sizes, whole file well under a minute."""
import json
import math
import random

import pytest
import torch

from surprisecurate.data import WindowBank, episode_ids, fit_norm, load_cache, make_split, read_split
from surprisecurate.experiment import run_experiment
from surprisecurate.planner import cem_plan
from surprisecurate.predictor import LatentPredictor, load_checkpoint, save_checkpoint
from surprisecurate.rules import rule_flags
from surprisecurate.surprise import METHODS, build_subsets, check_oof, episode_surprise, out_of_fold_scores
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
    # the surprise rule drops the extreme top and flagged episodes when it can
    subs = build_subsets(scores, 0.4, flags, seed=0, with_detail=True)
    assert ids[0] not in subs["surprise"] and ids[0] not in subs["surprise_only"]
    assert not any(flags[i] for i in subs["surprise"])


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
