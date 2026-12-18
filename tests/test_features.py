"""Adapter logic in features.py: no downloads unless SURPRISECURATE_NETWORK=1 is set."""
import os

import numpy as np
import pytest
import torch

from surprisecurate.features import (
    META_KEYS,
    THUMB_K,
    THUMB_SIZE,
    align_actions,
    build_record,
    clip_indices,
    make_thumbs,
    save_record,
    step_frames,
    thumb_indices,
    validate_record,
)

NETWORK = os.environ.get("SURPRISECURATE_NETWORK") == "1"


def test_step_frames_start_full_clip_and_stride():
    f = step_frames(length=40, stride=6, clip_len=8)
    assert f == [7, 13, 19, 25, 31, 37]
    assert all(b - a == 6 for a, b in zip(f, f[1:]))
    assert f[-1] < 40


def test_step_frames_short_episode():
    assert step_frames(length=5, stride=6, clip_len=8) == [4]
    assert step_frames(length=0, stride=6, clip_len=8) == []


def test_clip_indices_end_at_step_frame():
    c = clip_indices([7, 13], clip_len=8)
    assert c.shape == (2, 8)
    assert c[0].tolist() == list(range(0, 8))
    assert c[1].tolist() == list(range(6, 14))
    # only a short episode ever needs padding, and it repeats frame 0
    assert clip_indices([2], clip_len=4)[0].tolist() == [0, 0, 1, 2]


def test_align_actions_next_step_target_and_clamp():
    L, stride = 30, 6
    actions = np.arange(L, dtype=np.float32)[:, None].repeat(2, axis=1)  # action value == frame index
    fidx = step_frames(L, stride, clip_len=8)  # [7, 13, 19, 25]
    a = align_actions(actions, fidx, stride)
    assert a.dtype == np.float32 and a.shape == (len(fidx), 2)
    assert a[:, 0].tolist() == [13, 19, 25, 29]  # next step's frame; last one clamped to L-1
    # a[t] is exactly the action at the frame of step t+1
    assert a[:-1, 0].tolist() == fidx[1:]


def test_thumb_indices_even_and_bounded():
    idx = thumb_indices(100)
    assert len(idx) == THUMB_K and idx[0] == 0 and idx[-1] == 99
    assert idx == sorted(idx)
    assert len(thumb_indices(3)) == THUMB_K


def test_make_thumbs_shape_dtype():
    frames = torch.randint(0, 256, (THUMB_K, 3, 48, 64), dtype=torch.uint8)
    th = make_thumbs(frames)
    assert th.dtype == torch.uint8 and tuple(th.shape) == (THUMB_K, THUMB_SIZE, THUMB_SIZE, 3)
    flat = torch.full((1, 3, 48, 64), 200, dtype=torch.uint8)
    assert (make_thumbs(flat) == 200).all()


def _record(T=5, D=16, A=6):
    fidx = step_frames(T * 6 + 7, 6, 8)[:T]
    meta = {"repo_id": "user/ds", "episode_index": np.int64(3), "fps": 30, "stride": 6,
            "frame_index": [np.int64(x) for x in fidx], "camera_key": "observation.images.front", "task": None}
    thumbs = torch.zeros(THUMB_K, THUMB_SIZE, THUMB_SIZE, 3, dtype=torch.uint8)
    return build_record(torch.randn(T, D), np.random.randn(T, A), meta, thumbs)


def test_record_round_trip_weights_only(tmp_path):
    rec = _record()
    path = tmp_path / "ep_00003.pt"
    save_record(path, rec)
    assert not list(tmp_path.glob("*.tmp"))
    back = torch.load(path, weights_only=True)
    validate_record(back)
    assert back["z"].dtype == torch.float16 and back["z"].shape == (5, 16)
    assert back["a"].dtype == torch.float32 and back["a"].shape == (5, 6)
    assert set(back["meta"]) == set(META_KEYS)
    m = back["meta"]
    assert type(m["episode_index"]) is int and m["episode_index"] == 3
    assert type(m["fps"]) is float and type(m["stride"]) is int and m["task"] == ""
    assert all(type(x) is int for x in m["frame_index"]) and len(m["frame_index"]) == 5


def test_validate_rejects_contract_breaks():
    rec = _record()
    bad = dict(rec, z=rec["z"].float())
    with pytest.raises(ValueError):
        validate_record(bad)
    bad = dict(rec, a=rec["a"][:-1])
    with pytest.raises(ValueError):
        validate_record(bad)
    bad = dict(rec, meta={**rec["meta"], "extra": 1})
    with pytest.raises(ValueError):
        validate_record(bad)
    z = rec["z"].clone()
    z[0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_record(dict(rec, z=z))


def test_cached_files_match_contract_if_present():
    """If cache/ exists, every episode there must satisfy the contract (no network needed)."""
    from pathlib import Path

    files = sorted(Path(__file__).resolve().parents[1].joinpath("cache").glob("ep_*.pt"))
    if not files:
        pytest.skip("no cache/ yet")
    for f in files[:5]:
        validate_record(torch.load(f, weights_only=True))


class _FakeMeta:
    robot_type = "so_follower"
    info = {"codebase_version": "v3.0"}
    total_frames = 1234
    video_keys = ["observation.images.top", "observation.images.wrist"]
    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": ["a", "b", "c", "d", "e", "f"]},
        "observation.images.top": {"dtype": "video", "shape": (720, 1280, 3)},
    }


def test_describe_is_plain_json():
    import json

    from surprisecurate.features import LeRobotEpisodes

    src = LeRobotEpisodes.__new__(LeRobotEpisodes)  # skip the download in __init__
    src.meta, src.camera_key = _FakeMeta(), "observation.images.top"
    d = src.describe()
    assert json.loads(json.dumps(d)) == d
    assert d["action_dim"] == 6 and d["action_names"] == ["a", "b", "c", "d", "e", "f"]
    assert d["camera_shape"] == [720, 1280, 3] and d["robot_type"] == "so_follower"
    src.meta.features = {**_FakeMeta.features, "action": {"shape": (2,), "names": {"motors": ["x", "y"]}}}
    assert src.describe()["action_names"] == ["x", "y"]


class _FakeSrc:
    """Synthetic episode: frame f is a flat image of value f, action f, 25 fps."""
    repo_id, camera_key, fps = "user/fake", "observation.images.top", 25.0

    def __init__(self, L):
        self.L = L
        self.calls = []

    def table(self, ep):
        return {"frame_index": np.arange(self.L), "timestamp": np.arange(self.L) / self.fps,
                "action": np.arange(self.L, dtype=np.float32)[:, None].repeat(3, axis=1)}

    def frames(self, ep, ids, ts):
        self.calls.append(len(ids))
        return torch.tensor(ids, dtype=torch.uint8)[:, None, None, None].expand(-1, 3, 20, 30).clone()

    def task(self, ep):
        return "t"


class _FakeEnc:
    clip_len, dim = 4, 2

    def preprocess(self, frames):
        return frames.float()[:, :, :4, :4]

    def encode_pixels(self, px, clips, batch=8):
        # z[t] = (mean of the clip's last frame value, clip length) so the test can check alignment
        x = px[torch.as_tensor(clips)]  # [T, clip_len, 3, 4, 4]
        return torch.stack([x[:, -1].mean(dim=(1, 2, 3)), torch.full((len(clips),), float(clips.shape[1]))], 1)


def test_cache_episode_chunked_decode_keeps_alignment():
    from surprisecurate.features import DECODE_CHUNK, cache_episode

    L, stride = 200, 5
    src = _FakeSrc(L)
    rec = cache_episode(src, _FakeEnc(), ep=0, stride=stride, batch=8)
    validate_record(rec)
    fidx = step_frames(L, stride, 4)
    assert rec["meta"]["frame_index"] == fidx
    assert rec["z"][:, 0].float().tolist() == [float(f) for f in fidx]  # each step embeds the clip ending at its frame
    assert rec["a"][:, 0].tolist() == align_actions(src.table(0)["action"], fidx, stride)[:, 0].tolist()
    assert max(src.calls) <= DECODE_CHUNK and len(src.calls) > 1  # decoded in chunks
    assert rec["thumbs"][:, 0, 0, 0].tolist() == [round(min(f, 255)) for f in thumb_indices(L)]


@pytest.mark.skipif(not NETWORK, reason="set SURPRISECURATE_NETWORK=1 to download the model and a dataset")
def test_real_encoder_and_dataset_one_episode(tmp_path):
    from surprisecurate.features import LeRobotEpisodes, VJEPA2Encoder, cache_episode

    src = LeRobotEpisodes(os.environ.get("SURPRISECURATE_REPO", "RoboColosseum/so101-stack-cubes"),
                          os.environ.get("SURPRISECURATE_CAMERA"), os.environ.get("SURPRISECURATE_REVISION"))
    enc = VJEPA2Encoder()
    ep = src.episode_indices[0]
    rec = cache_episode(src, enc, ep, stride=6, batch=8)
    assert rec["z"].shape[1] == enc.dim
    assert rec["z"].shape[0] == len(step_frames(src.length(ep), 6, enc.clip_len))
    z = rec["z"].float()
    assert z.std(dim=0).mean() > 0  # latents vary over time
