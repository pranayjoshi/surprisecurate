"""Planted corruption (surprisecurate.corrupt): no downloads, no real encoder."""
import json

import numpy as np
import pytest
import torch

from surprisecurate.corrupt import (
    TYPES,
    build_levels,
    donor_thumb_ids,
    freeze_map,
    level_name,
    mismatch_actions,
    plan_corruption,
    reencode_frozen,
    sanity,
    sha256,
    swap_clip,
    validate_planted_record,
)
from surprisecurate.data import make_split
from surprisecurate.features import (
    THUMB_K,
    THUMB_SIZE,
    align_actions,
    build_record,
    clip_indices,
    save_record,
    step_frames,
    thumb_indices,
)

CLIP, STRIDE, D, A = 8, 6, 16, 6
LEVELS = [0.0, 0.1, 0.2, 0.4]


def _fake_cache(d, n=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    for i in range(n):
        L = 150 + 13 * (i % 7)  # varied lengths
        fidx = step_frames(L, STRIDE, CLIP)
        T = len(fidx)
        meta = {"repo_id": "fake/ds", "episode_index": i, "fps": 30.0, "stride": STRIDE,
                "frame_index": fidx, "camera_key": "cam", "task": "t"}
        thumbs = torch.randint(0, 255, (THUMB_K, THUMB_SIZE, THUMB_SIZE, 3), dtype=torch.uint8, generator=g)
        z = torch.cumsum(torch.randn(T, D, generator=g) * 0.1, 0)
        save_record(d / f"ep_{i:05d}.pt", build_record(z, torch.randn(T, A, generator=g).numpy(), meta, thumbs))
    (d / "manifest.json").write_text(json.dumps({"clip_len": CLIP, "stride": STRIDE}))
    ids = [f"ep_{i:05d}" for i in range(n)]
    return make_split(ids, 0.2, 0)


def _lengths(d, ids):
    out, fi = {}, {}
    for i in ids:
        r = torch.load(d / f"{i}.pt", weights_only=True)
        out[i], fi[i] = len(r["z"]), r["meta"]["frame_index"]
    return out, fi


class FakeSrc:
    """Frame f is a constant image of value f (uint8 wraps are avoided by keeping L < 256)."""

    def __init__(self, L):
        self.L = L

    def table(self, ep):
        return {"action": np.arange(self.L, dtype=np.float32)[:, None].repeat(A, 1),
                "timestamp": np.arange(self.L) / 30.0, "frame_index": np.arange(self.L)}

    def frames(self, ep, ids, ts):
        return torch.tensor(ids, dtype=torch.uint8)[:, None, None, None].expand(len(ids), 3, 40, 60).clone()


class FakeEnc:
    """'Latent' of a clip = the frame values it shows (first channel pixel of each frame)."""
    clip_len = CLIP

    def encode_episode(self, frames, clips, batch=8):
        v = frames[:, 0, 0, 0].float()
        return v[torch.as_tensor(clips)]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    split = _fake_cache(cache)
    lengths, fi = _lengths(cache, split["pool"])
    plan = plan_corruption(split["pool"], lengths, fi, seed=0, max_level=max(LEVELS), clip_len=CLIP)
    # stand-in for the re-encode: a constant latent over the fully frozen steps
    frozen = {}
    for eid, spec in plan:
        if spec["type"] == "frozen_camera":
            r = torch.load(cache / f"{eid}.pt", weights_only=True)
            z = r["z"].clone()
            a0, a1 = spec["params"]["fully_frozen_steps"]
            z[a0:a1] = z[a0]
            frozen[eid] = {"z": z, "thumbs": r["thumbs"]}
    out = tmp_path_factory.mktemp("planted")
    build_levels(cache, out, split, "split.json", plan, LEVELS, 0, frozen)
    return cache, out, split, plan


def _episodes(out, level):
    return json.loads((out / level_name(level) / "corruption.json").read_text())["episodes"]


def test_nesting_same_type_and_params(built):
    _, out, split, _ = built
    n_pool = len(split["pool"])
    prev = {}
    for lv in LEVELS:
        eps = _episodes(out, lv)
        assert len(eps) == round(lv * n_pool)
        assert set(prev) <= set(eps)
        for i, spec in prev.items():
            assert eps[i] == spec
        prev = eps
    assert _episodes(out, 0.0) == {}


def test_plan_is_deterministic_and_seeded(built):
    cache, _, split, plan = built
    lengths, fi = _lengths(cache, split["pool"])
    again = plan_corruption(split["pool"], lengths, fi, seed=0, max_level=0.4, clip_len=CLIP)
    assert again == plan
    other = plan_corruption(split["pool"], lengths, fi, seed=1, max_level=0.4, clip_len=CLIP)
    assert [e for e, _ in other] != [e for e, _ in plan]
    # a smaller max level is a prefix of the larger plan
    small = plan_corruption(split["pool"], lengths, fi, seed=0, max_level=0.2, clip_len=CLIP)
    assert small == plan[: len(small)]


def test_only_pool_and_donors_from_pool(built):
    _, out, split, _ = built
    for lv in LEVELS:
        for i, spec in _episodes(out, lv).items():
            assert i in split["pool"]
            if "donor" in spec["params"]:
                assert spec["params"]["donor"] in split["pool"] and spec["params"]["donor"] != i


def test_type_balance():
    pool = [f"ep_{i:05d}" for i in range(80)]
    lengths = {i: 60 + k % 40 for k, i in enumerate(pool)}
    fi = {i: step_frames(6 * lengths[i] + 5, STRIDE, CLIP) for i in pool}
    for i in pool:
        lengths[i] = len(fi[i])
    plan = plan_corruption(pool, lengths, fi, seed=0, max_level=0.4, clip_len=CLIP)
    for k in (8, 16, 32):
        counts = [sum(1 for _, s in plan[:k] if s["type"] == t) for t in TYPES]
        assert sum(counts) == k and max(counts) - min(counts) <= 1


def test_test_and_clean_episodes_byte_identical(built):
    cache, out, split, _ = built
    for lv in LEVELS:
        eps = _episodes(out, lv)
        for f in sorted(cache.glob("ep_*.pt")):
            g = out / level_name(lv) / f.name
            assert g.exists()
            if f.stem in split["test"] or f.stem not in eps:
                assert sha256(g) == sha256(f)
            else:
                assert sha256(g) != sha256(f)


def test_format_contract_weights_only(built):
    cache, out, split, _ = built
    for lv in LEVELS:
        d = out / level_name(lv)
        ids = sorted(p.stem for p in d.glob("ep_*.pt"))
        assert ids == sorted(split["pool"] + split["test"])
        eps = _episodes(out, lv)
        man = json.loads((d / "manifest.json").read_text())
        assert man["planted"]["level"] == lv and man["planted"]["n_corrupted"] == len(eps)
        assert man["clip_len"] == CLIP  # copied from the source manifest
        for i in ids:
            r = torch.load(d / f"{i}.pt", weights_only=True)
            validate_planted_record(r)
            c = r["meta"].get("corruption")
            if i in eps:
                assert c == eps[i]
            else:
                assert c is None
    assert not list(out.rglob("*.tmp"))


def test_corrupted_records_follow_their_type(built):
    cache, out, _, _ = built
    for i, spec in _episodes(out, 0.4).items():
        clean = torch.load(cache / f"{i}.pt", weights_only=True)
        r = torch.load(out / "p40" / f"{i}.pt", weights_only=True)
        p = spec["params"]
        assert r["z"].shape == clean["z"].shape and r["a"].shape == clean["a"].shape
        if spec["type"] == "mismatched_actions":
            assert torch.equal(r["z"], clean["z"]) and torch.equal(r["thumbs"], clean["thumbs"])
            donor = torch.load(cache / f"{p['donor']}.pt", weights_only=True)
            assert torch.equal(r["a"], donor["a"][: len(r["a"])])
        else:
            assert torch.equal(r["a"], clean["a"])
        if spec["type"] == "swapped_clip":
            c = p["cut_step"]
            assert 0.3 * len(clean["z"]) <= c <= 0.7 * len(clean["z"])
            assert torch.equal(r["z"][:c], clean["z"][:c]) and not torch.equal(r["z"][c:], clean["z"][c:])


def test_mismatch_actions_truncate_and_pad():
    a = torch.zeros(5, 2)
    donor = torch.arange(16, dtype=torch.float32).view(8, 2)
    out = mismatch_actions(a, donor, {"pad_steps": 0})
    assert torch.equal(out, donor[:5]) and out.dtype == torch.float32
    short = torch.arange(6, dtype=torch.float32).view(3, 2)
    out = mismatch_actions(a, short, {"pad_steps": 2})
    assert torch.equal(out[:3], short) and torch.equal(out[3:], short[-1:].expand(2, 2))


def test_swap_clip_same_step_and_thumbs():
    z = torch.zeros(10, 3, dtype=torch.float16)
    dz = torch.arange(36, dtype=torch.float16).view(12, 3)
    th = torch.zeros(6, 4, 4, 3, dtype=torch.uint8)
    dth = torch.full((6, 4, 4, 3), 7, dtype=torch.uint8)
    p = {"cut_step": 4, "donor_from_step": 4, "donor_to_step": 10}
    z2, th2, ks = swap_clip(z, th, dz, dth, p)
    assert torch.equal(z2[:4], z[:4]) and torch.equal(z2[4:], dz[4:10])
    assert ks == donor_thumb_ids(4, 10, 6) == [2, 3, 4, 5]  # k/5 >= 0.4
    assert (th2[:2] == 0).all() and (th2[2:] == 7).all()
    assert torch.equal(z, torch.zeros(10, 3, dtype=torch.float16))  # input untouched
    with pytest.raises(ValueError):
        swap_clip(z, th, dz, dth, {"cut_step": 4, "donor_from_step": 8, "donor_to_step": 14})


def test_freeze_map():
    assert [freeze_map(f, 3, 6) for f in range(8)] == [0, 1, 2, 3, 3, 3, 6, 7]  # [start, stop)


def test_reencode_frozen_with_mocked_encoder():
    L = 200
    fidx = step_frames(L, STRIDE, CLIP)
    s, e = 50, 140
    params = {"freeze_from_frame": s, "freeze_to_frame": e}
    z, thumbs, a = reencode_frozen(FakeSrc(L), FakeEnc(), 0, params, STRIDE, 8, expect_frame_index=fidx)
    clips = clip_indices(fidx, CLIP)
    assert z.shape == (len(fidx), CLIP)
    for t, row in enumerate(clips):
        want = [s if s <= f < e else f for f in row]
        assert z[t].tolist() == want
    fully = [t for t, f in enumerate(fidx) if f - CLIP + 1 >= s and f < e]
    assert len(fully) > 5
    for t in fully:
        assert (z[t] == s).all()
    d = (z[1:] - z[:-1]).norm(dim=1)
    assert (d[fully[0]:fully[-1]] == 0).all()
    assert (d[: fully[0] - 2] > 0).all() and (d[fully[-1] + 2:] > 0).all()
    # thumbs show the frozen frames; actions are the true aligned actions
    want_th = [s if s <= f < e else f for f in thumb_indices(L)]
    assert thumbs.shape == (THUMB_K, THUMB_SIZE, THUMB_SIZE, 3)
    assert thumbs[:, 0, 0, 0].tolist() == want_th
    assert np.array_equal(a, align_actions(FakeSrc(L).table(0)["action"], fidx, STRIDE))
    with pytest.raises(ValueError):
        reencode_frozen(FakeSrc(L), FakeEnc(), 0, params, STRIDE, 8, expect_frame_index=fidx[:-1])


def test_frozen_params_span(built):
    _, _, _, plan = built
    for eid, spec in plan:
        if spec["type"] != "frozen_camera":
            continue
        p = spec["params"]
        assert 0.3 - 1e-3 <= p["frac_of_encoded_frames"] <= 0.6 + 1e-3
        assert 0 <= p["freeze_from_frame"] < p["freeze_to_frame"] <= p["encoded_frames"]
        a0, a1 = p["fully_frozen_steps"]
        assert a1 > a0


def test_sanity_on_fake(built):
    cache, out, split, _ = built
    res = sanity(cache, out, split, LEVELS, CLIP)
    assert res["clean_files_not_byte_identical"] == []
    assert all(v["z_bit_identical"] for v in res["mismatched_actions"].values())
    assert all(v["consec_dist_inside_max"] == 0 for v in res["frozen_camera"].values())
