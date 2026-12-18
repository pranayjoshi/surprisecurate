"""Rules baseline and the Physlint -> flags mapping. Synthetic tensors only: no downloads, no model."""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from surprisecurate import physlint_flags as pf
from surprisecurate import rules
from surprisecurate.rules import (RuleConfig, check_episode, fit_reference, flagged, longest_run, merge_external,
                                  rule_flags, standin_corruptions)

D, A = 64, 6


def walk_episode(i: int, T: int = 60, seed: int = 0, step: float = 1.0) -> dict:
    """Smooth random-walk latents (steady step size) and a smooth random-walk action."""
    g = torch.Generator().manual_seed(seed * 1000 + i)
    z = torch.cumsum(torch.randn(T, D, generator=g) * step / D ** 0.5, 0)
    a = torch.cumsum(torch.randn(T, A, generator=g) * 0.1, 0) + torch.sin(torch.linspace(0, 6, T))[:, None]
    return {"id": f"ep_{i:05d}", "z": z.half(), "a": a.float(), "meta": {"episode_index": i}}


@pytest.fixture(scope="module")
def clean():
    return [walk_episode(i, T=50 + (i * 7) % 20) for i in range(40)]


# --------------------------------------------------------------------------- detectors on constructed tensors

def test_longest_run():
    assert longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == 3
    assert longest_run(np.array([], bool)) == 0
    assert longest_run(np.zeros(5, bool)) == 0 and longest_run(np.ones(5, bool)) == 5


def test_frozen_span_is_flagged_and_short_pause_is_not(clean):
    ref = fit_reference(clean)
    cfg = RuleConfig()
    ep = dict(clean[0])
    z = ep["z"].clone()
    z[20:34] = z[20]  # 13 identical steps -> 13 zero-distance steps
    why, st = check_episode({**ep, "z": z}, ref, cfg)
    assert "frozen_span" in why and st["frozen_run"] >= 13
    z = ep["z"].clone()
    z[20:22] = z[20]  # 1 zero step: shorter than frozen_run
    why, st = check_episode({**ep, "z": z}, ref, cfg)
    assert "frozen_span" not in why and st["frozen_run"] == 1
    # the run has to be contiguous: alternating still steps never reach frozen_run
    z = ep["z"].clone()
    for t in range(10, 24, 2):  # 7 of ~59 steps: under frozen_max too
        z[t + 1] = z[t]
    why, st = check_episode({**ep, "z": z}, ref, cfg)
    assert st["frozen_run"] == 1 and "frozen_span" not in why


def test_frozen_run_threshold_is_respected(clean):
    ref = fit_reference(clean)
    ep = dict(clean[1])
    z = ep["z"].clone()
    z[10:15] = z[10]  # 4 zero steps
    assert "frozen_span" in check_episode({**ep, "z": z}, ref, RuleConfig(frozen_run=4))[0]
    assert "frozen_span" not in check_episode({**ep, "z": z}, ref, RuleConfig(frozen_run=5, frozen_max=0.5))[0]


def test_latent_jump_is_flagged(clean):
    ref = fit_reference(clean)
    ep = dict(clean[2])
    z = ep["z"].clone()
    z[30:] += 6.0 * torch.randn(1, D).sign()  # a splice: one large step between t=29 and t=30, smooth after
    why, st = check_episode({**ep, "z": z}, ref, RuleConfig())
    assert "latent_jump" in why and st["latent_jump"] > RuleConfig().latent_jump_k
    assert "frozen_span" not in why
    # a jump of ordinary size is not flagged
    z = ep["z"].clone()
    z[30:] += 0.5 * torch.randn(1, D).sign() / 8
    assert "latent_jump" not in check_episode({**ep, "z": z}, ref, RuleConfig())[0]


def test_existing_rules_still_fire(clean):
    ref = fit_reference(clean)
    cfg = RuleConfig()
    ep = dict(clean[3])
    a = ep["a"].clone()
    a[:, :] = a[0]
    assert "static_arm" in check_episode({**ep, "a": a}, ref, cfg)[0]
    a = ep["a"].clone()
    a[10, 2] += 50.0
    assert "action_spike" in check_episode({**ep, "a": a}, ref, cfg)[0]
    a = ep["a"].clone()
    a[5, 0] = float("nan")
    why = check_episode({**ep, "a": a}, ref, cfg)[0]
    assert "nonfinite" in why and "frozen_span" not in why
    short = {**ep, "z": ep["z"][:15], "a": ep["a"][:15]}
    assert "too_short" in check_episode(short, ref, cfg)[0]
    long = walk_episode(99, T=400)
    assert "too_long" in check_episode(long, ref, cfg)[0]


def test_no_flags_on_smooth_random_walks(clean):
    flags = rule_flags(clean, clean)
    assert not any(flags["reasons"].values()), {i: r for i, r in flags["reasons"].items() if r}
    # out of sample: thresholds fit on 30, applied to 10 unseen walks (different seeds)
    held = [walk_episode(100 + i, T=50 + (i * 5) % 20, seed=7) for i in range(10)]
    assert not any(rule_flags(held, clean[:30])["reasons"].values())


def test_standin_corruptions_are_caught_or_invisible_as_expected(clean):
    eps, planted = standin_corruptions(clean, frac=0.5, seed=1)
    assert set(planted.values()) == {"frozen_camera", "mismatched_actions", "swapped_clip"}
    assert len(planted) == 20
    flags = rule_flags(eps, eps)
    for i, t in planted.items():
        if t == "frozen_camera":
            assert "frozen_span" in flags["reasons"][i]
        if t == "mismatched_actions":  # plausible actions from another episode: no cheap rule sees this
            assert not flags["reasons"][i]
    sc = rules.per_type_scores(flags, planted, [e["id"] for e in eps])
    assert sc["rules"]["frozen_span"]["frozen_camera"]["recall"] == 1.0
    assert sc["rules"]["ANY_RULE"]["mismatched_actions"]["recall"] == 0.0
    assert sc["rules"]["frozen_span"]["clean_flagged"] == 0


def test_clean_false_positive_helper_counts_per_rule(clean):
    res = rules.clean_false_positives(clean, n_splits=3)
    assert res["held_out"]["n"] == 3 * 8 and res["in_sample"]["n"] == 3 * 32
    assert res["held_out"]["any"] == 0


# --------------------------------------------------------------------------- API compatibility with experiment.py

def test_api_matches_experiment_py(clean):
    cfg = RuleConfig.from_kv(["spike_k=3", "frozen_run=5", "min_len=10", "latent_jump_k=1.4"])
    assert cfg.spike_k == 3.0 and cfg.frozen_run == 5 and isinstance(cfg.frozen_run, int) and cfg.min_len == 10
    assert RuleConfig.from_kv(None) == RuleConfig() == RuleConfig.from_kv([])
    with pytest.raises(KeyError):
        RuleConfig.from_kv(["no_such_rule=1"])
    assert list(inspect.signature(rule_flags).parameters) == ["episodes", "ref_episodes", "cfg"]
    assert list(inspect.signature(check_episode).parameters) == ["ep", "ref", "cfg"]
    assert list(inspect.signature(fit_reference).parameters) == ["episodes"]
    assert list(inspect.signature(merge_external).parameters) == ["flags", "external"]
    assert list(inspect.signature(flagged).parameters) == ["flags"]

    pool, test = clean[:30], clean[30:]
    flags = rule_flags(pool + test, pool, cfg)  # exactly how experiment.py calls it
    assert set(flags) == {"reasons", "stats", "reference", "config"}
    assert set(flags["reasons"]) == {e["id"] for e in clean} == set(flags["stats"])
    assert flags["config"]["spike_k"] == 3.0 and set(flags["config"]) == set(RuleConfig.__dataclass_fields__)
    for i in flags["reasons"]:
        assert isinstance(flags["reasons"][i], list)
        assert {"T", "motion", "max_jump", "frozen_frac"} <= set(flags["stats"][i])
    assert rule_flags(pool, pool)["config"] == rules.asdict(RuleConfig())
    import json
    json.dumps(flags)  # experiment.py writes flags.json

    first = clean[0]["id"]
    merged = merge_external(flags, {first: True, clean[1]["id"]: False, "ep_missing": True})
    assert merged["reasons"][first] == ["external"] and not merged["reasons"][clean[1]["id"]]
    assert "ep_missing" not in merged["reasons"]
    merge_external(merged, {first: True})
    assert merged["reasons"][first] == ["external"]  # no duplicate reason
    fl = flagged(merged)
    assert fl[first] is True and fl[clean[1]["id"]] is False and set(fl) == set(flags["reasons"])


def test_reference_has_the_keys_used_before(clean):
    ref = fit_reference(clean)
    for k in ("median_len", "a_std_scale", "median_motion", "da_p99", "dz_median", "dz_p99"):
        assert k in ref
    assert len(ref["a_std_scale"]) == A and len(ref["da_p99"]) == A


# --------------------------------------------------------------------------- Physlint mapping (mocked report)

def finding(rule, severity="error", episode="episode_000012", message="m"):
    return {"rule_id": rule, "severity": severity, "message": message, "location": {"episode": episode}}


def report(*findings, extra_rules=()):
    by_rule: dict[str, list] = {}
    for f in findings:
        by_rule.setdefault(f["rule_id"], []).append(f)
    results = [{"rule_id": r, "status": "failed", "findings": fs} for r, fs in by_rule.items()]
    results += [{"rule_id": r, "status": "passed", "findings": []} for r in extra_rules]
    return {"physlint_version": "0.5.0", "status": "failed", "dataset_path": "hf://x@abc", "source_revision": "abc",
            "results": results}


INDEX_TO_CACHE = {12: "ep_00012", 13: "ep_00013", 30: "ep_00030"}  # cache ids need not equal the dataset index


def test_mapping_flags_error_content_findings_by_episode_index():
    rep = report(finding("video.black_frames", "error", "episode_000012"),
                 finding("numeric.finite_values", "critical", "episode_000030"),
                 extra_rules=("video.decode",))
    flags, det = pf.map_report(rep, INDEX_TO_CACHE)
    assert flags == {"ep_00012": True, "ep_00013": False, "ep_00030": True}
    assert det["n_flagged"] == 2 and det["n_cache_episodes"] == 3
    assert det["episodes"]["ep_00012"]["rules"]["video.black_frames"] == {
        "severity": "error", "count": 1, "first_message": "m"}
    assert det["rule_summary"]["video.decode"]["status"] == "passed"


def test_mapping_uses_inventory_ids_over_digits():
    rep = report(finding("video.black_frames", "error", "rec-A"))
    flags, _ = pf.map_report(rep, INDEX_TO_CACHE, {"rec-A": 13})
    assert flags["ep_00013"] and not flags["ep_00012"]
    flags, det = pf.map_report(rep, INDEX_TO_CACHE)  # no digits in the id and no inventory -> cannot map
    assert not any(flags.values()) and det["ignored_findings"]["unmapped_episode"] == 1


def test_mapping_severity_threshold_is_an_option():
    rep = report(finding("video.frozen_frames", "warning", "episode_000013"),
                 finding("video.black_frames", "error", "episode_000012"))
    assert pf.map_report(rep, INDEX_TO_CACHE)[0] == {"ep_00012": True, "ep_00013": False, "ep_00030": False}
    flags, det = pf.map_report(rep, INDEX_TO_CACHE, min_severity="warning")
    assert flags["ep_00013"] and flags["ep_00012"]
    flags, det = pf.map_report(rep, INDEX_TO_CACHE, min_severity="critical")
    assert not any(flags.values()) and det["ignored_findings"]["below_min_severity"] == 2
    with pytest.raises(ValueError):
        pf.map_report(rep, INDEX_TO_CACHE, min_severity="fatal")


def test_mapping_keeps_dataset_wide_and_metadata_findings_out_of_episode_flags():
    rep = report(finding("manifest.required_files", "error", None, "missing info"),   # dataset-wide
                 finding("temporal.max_gap", "error", None),                           # dataset-wide, content rule
                 finding("episode.valid_boundaries", "error", "episode_000012"),       # metadata rule with an episode
                 finding("manifest.shape_consistency", "critical", "episode_000013"))
    flags, det = pf.map_report(rep, INDEX_TO_CACHE)
    assert not any(flags.values())
    assert [d["rule_id"] for d in det["dataset_level_findings"]] == ["manifest.required_files", "temporal.max_gap"]
    assert det["ignored_findings"]["metadata_rule"] == 2
    flags, _ = pf.map_report(rep, INDEX_TO_CACHE, include_metadata=True)
    assert flags == {"ep_00012": True, "ep_00013": True, "ep_00030": False}


def test_mapping_ignores_episodes_missing_from_the_cache_and_counts_repeats():
    rep = report(finding("video.black_frames", "error", "episode_000099"),
                 finding("video.black_frames", "error", "episode_000012"),
                 finding("video.black_frames", "critical", "episode_000012"))
    flags, det = pf.map_report(rep, INDEX_TO_CACHE)
    assert flags["ep_00012"] and sum(flags.values()) == 1
    assert det["ignored_findings"]["episode_not_in_cache"] == 1
    assert det["ignored_episode_identifiers"]["episode_not_in_cache"] == ["episode_000099"]
    assert det["episodes"]["ep_00012"]["rules"]["video.black_frames"]["count"] == 2
    assert det["episodes"]["ep_00012"]["rules"]["video.black_frames"]["severity"] == "critical"


def test_mapping_accepts_pydantic_like_reports_and_empty_reports():
    class Fake:
        def model_dump(self, mode="python"):
            return report(finding("video.black_frames", "error", "episode_000013"))
    assert pf.map_report(Fake(), INDEX_TO_CACHE)[0]["ep_00013"]
    flags, det = pf.map_report({"results": []}, INDEX_TO_CACHE)
    assert not any(flags.values()) and det["n_flagged"] == 0


def test_cache_index_map_uses_meta_not_file_names(tmp_path):
    for name, idx in (("ep_00000", 12), ("ep_00001", 13)):
        torch.save({"z": torch.zeros(3, 2).half(), "a": torch.zeros(3, 1), "meta": {"episode_index": idx}},
                   tmp_path / f"{name}.pt")
    assert pf.cache_index_map(tmp_path) == {12: "ep_00000", 13: "ep_00001"}
    flags, _ = pf.map_report(report(finding("video.black_frames", "error", "episode_000012")),
                             pf.cache_index_map(tmp_path))
    assert flags == {"ep_00000": True, "ep_00001": False}
    torch.save({"z": torch.zeros(3, 2).half(), "a": torch.zeros(3, 1), "meta": {"episode_index": 12}},
               tmp_path / "ep_00002.pt")
    with pytest.raises(ValueError):
        pf.cache_index_map(tmp_path)


def test_physlint_flags_merge_into_the_rules_flags(clean):
    flags = rule_flags(clean, clean)
    ext = {clean[4]["id"]: True}
    assert flagged(merge_external(flags, ext))[clean[4]["id"]]
    assert sum(flagged(flags).values()) == 1
