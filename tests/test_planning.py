"""Offline planning eval: synthetic, CPU only, a few seconds."""
import json

import pytest
import torch

from surprisecurate.data import make_split, write_split
from surprisecurate.plan_eval import (action_metrics, baselines, make_pairs, pair_tensors, pairs_hash,
                                      plan_and_score, run)
from surprisecurate.planner import cem_plan, cem_plan_batch, knot_matrix
from surprisecurate.predictor import LatentPredictor, save_checkpoint
from surprisecurate.synthetic import make_synthetic_cache

FAST_CEM = dict(samples=32, elites=8, iters=2)


class LinearArm(torch.nn.Module):
    """Known dynamics with the robot's 'action = next joint target' semantics:
    z_{t+1} = (1 - alpha) z_t + alpha B a_t, B [A, D] full rank, identity normalisation."""

    def __init__(self, D=24, A=6, alpha=0.8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.B = torch.nn.Parameter(torch.randn(A, D, generator=g) / A ** 0.5, requires_grad=False)
        self.alpha = alpha
        for k, n in (("z_mean", D), ("z_std", D), ("a_mean", A), ("a_std", A)):
            self.register_buffer(k, torch.zeros(n) if "mean" in k else torch.ones(n))

    def step_n(self, zn, an):
        return (1 - self.alpha) * zn + self.alpha * an @ self.B


def _linear_episodes(model, n=6, T=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    eps = []
    for i in range(n):
        knots = torch.randn(T // 8 + 2, 6, generator=g) * 1.5  # smooth joint targets: interpolated waypoints
        a = torch.nn.functional.interpolate(knots.T[None], size=T, mode="linear", align_corners=True)[0].T
        z = [torch.zeros(model.B.shape[1])]
        for t in range(T - 1):
            z.append(model.step_n(z[-1][None], a[t][None])[0])
        eps.append({"id": f"ep_{i:05d}", "z": torch.stack(z).half(), "a": a.float()})
    return eps


def test_cem_recovers_actions_on_linear_system():
    torch.manual_seed(0)
    model = LinearArm()
    eps = _linear_episodes(model)
    pairs = make_pairs(eps, horizons=(4,), per_episode=6, seed=0)
    T = pair_tensors(eps, pairs)
    res = plan_and_score(model, T, eps=0.5, seed=0, cem=dict(samples=256, elites=32, iters=8, smooth=0.0))
    hold = baselines(T, torch.zeros(6), eps=0.5)["4"]["hold"]
    assert res["4"]["final_l1"] < 0.25 * hold["final_l1"], (res["4"]["final_l1"], hold["final_l1"])
    assert res["4"]["seq_l1"] < 0.5 * hold["seq_l1"]
    assert res["4"]["retrieval_top1"] > 0.8 and res["4"]["retrieval_rank"] < 0.02  # true motion ranks at the top
    # a model that ignores actions ranks at chance and cannot beat holding still
    flat = LinearArm()
    flat.B.data.zero_()
    r0 = plan_and_score(flat, T, eps=0.5, seed=0, cem=dict(FAST_CEM, smooth=0.5))
    assert abs(r0["4"]["retrieval_rank"] - 0.5) < 0.05
    assert r0["4"]["final_l1"] > 0.9 * hold["final_l1"]


def test_knot_matrix_and_planner_shapes():
    W = knot_matrix(8, 2)
    assert W.shape == (8, 3) and torch.allclose(W.sum(1), torch.ones(8))
    assert W[3, 1] == 1 and W[7, 2] == 1  # knots at t = 4 and t = 8
    assert torch.equal(knot_matrix(4, 4)[:, 1:], torch.eye(4))
    m = LatentPredictor(16, 3, hidden=16)
    assert cem_plan(m, torch.zeros(1, 16), torch.ones(16), horizon=5, samples=16, elites=4, iters=1).shape == (5, 3)
    a0 = torch.tensor([0.5, -0.5, 1.0])
    out = cem_plan_batch(m, torch.zeros(4, 16), torch.ones(4, 16), 6, a_init=a0, bound=0.1, knots=2, **FAST_CEM)
    assert out.shape == (4, 6, 3) and (out.abs() <= 0.1 + 1e-5).all()  # clipped to a_mean +/- bound * a_std


def test_action_metrics_units_and_baselines():
    a_true = torch.tensor([[[0.0, 0], [2, 4], [4, 8]]])
    a_prev = torch.zeros(1, 2)
    m = action_metrics(a_true.clone(), a_true, a_prev, eps=1.0)
    assert m["final_l1"] == 0 and m["seq_l1"] == 0 and m["success"] == 1 and m["n_moving"] == 1
    hold = action_metrics(a_prev[:, None].expand(-1, 3, -1), a_true, a_prev, eps=1.0)
    assert hold["final_l1"] == pytest.approx(6.0) and hold["seq_l1"] == pytest.approx(3.0)
    b = baselines({3: {"a_true": a_true, "a_prev": a_prev}}, torch.zeros(2), 1.0)["3"]
    assert b["interp_oracle"]["final_l1"] == 0 and b["hold"]["final_l1"] == pytest.approx(6.0)


def _results_dir(tmp_path, leak=False, missing_ids=False):
    cache, res = tmp_path / "cache", tmp_path / "res"
    make_synthetic_cache(cache, n_eps=12, T=30, D=16, A=6, seed=3)
    ids = sorted(p.stem for p in cache.glob("ep_*.pt"))
    split = make_split(ids, 0.25, 0)
    write_split(split, res / "split.json")
    (res / "ckpt").mkdir(parents=True)
    for s in (0, 1):
        for method, keep, n in (("random", 0.5, 4), ("full", 1.0, len(split["pool"]))):
            torch.manual_seed(s)
            m = LatentPredictor(16, 6, hidden=16)
            train_ids = split["pool"][:n]
            if leak and s == 1 and method == "full":
                train_ids = train_ids + split["test"][:1]
            extra = {} if (missing_ids and s == 0 and method == "random") else {"train_ids": train_ids}
            save_checkpoint(m, res / "ckpt" / f"{method}_keep{keep:.2f}_seed{s}.pt", subset=method, n_episodes=n,
                            seed=s, keep=keep, **extra)
    return cache, res, split


def test_identical_pairs_across_checkpoints(tmp_path):
    cache, res, split = _results_dir(tmp_path)
    rep = run(res, cache, pairs_per_episode=3, horizons=(2, 4), seed=0, device="cpu", cem=FAST_CEM, log=False)
    assert (res / "plan_report.json").exists() and (res / "plan_vs_data_kept.png").stat().st_size > 0
    assert {p["ep"] for p in rep["pairs"]} <= set(split["test"])
    assert len(rep["runs"]) == 4 and {r["pairs_hash"] for r in rep["runs"]} == {rep["pairs_hash"]}
    for r in rep["runs"]:
        for H in ("2", "4"):
            assert r["planning"][H]["n_pairs"] == rep["baselines"][H]["hold"]["n_pairs"]
    agg = rep["results_by_method"]
    assert agg["random"]["0.50"]["n_seeds"] == 2 and agg["full"]["1.00"]["4"]["final_l1"]["n"] == 2
    # the pairs depend only on TEST data and the seed: removing checkpoints or rerunning changes nothing
    for p in list((res / "ckpt").glob("random_*")):
        p.unlink()
    rep2 = run(res, cache, pairs_per_episode=3, horizons=(2, 4), seed=0, device="cpu", cem=FAST_CEM, log=False)
    assert rep2["pairs"] == rep["pairs"] and rep2["baselines"] == rep["baselines"]
    full = {r["ckpt"]: r["planning"]["4"]["final_l1"] for r in rep["runs"] if r["method"] == "full"}
    assert {r["ckpt"]: r["planning"]["4"]["final_l1"] for r in rep2["runs"]} == full  # CEM noise is seeded
    assert json.loads((res / "plan_report.json").read_text())["pairs_hash"] == pairs_hash(rep["pairs"])
    other = run(res, cache, pairs_per_episode=3, horizons=(2, 4), seed=1, device="cpu", cem=FAST_CEM, log=False)
    assert other["pairs"] != rep["pairs"]


def test_test_leak_assertion_fires(tmp_path):
    cache, res, _ = _results_dir(tmp_path, leak=True)
    with pytest.raises(AssertionError, match="TEST"):
        run(res, cache, pairs_per_episode=2, horizons=(2,), device="cpu", cem=FAST_CEM, log=False)
    assert not (res / "plan_report.json").exists()


def test_checkpoint_without_train_ids_is_refused(tmp_path):
    cache, res, _ = _results_dir(tmp_path / "x", missing_ids=True)
    with pytest.raises(AssertionError, match="train_ids"):
        run(res, cache, pairs_per_episode=2, horizons=(2,), device="cpu", cem=FAST_CEM, log=False)
