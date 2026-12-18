"""Step 1: encode every robot episode into per-step latents with a frozen V-JEPA 2 encoder.

Run once; everything downstream reads the cache.

    python -m surprisecurate.features --repo-id RoboColosseum/so101-stack-cubes --out cache/

Time sampling
-------------
A LeRobot episode has L frames at `fps`. Latent steps are taken every `stride` source frames,
starting at frame `clip_len - 1` so every clip is full (no padding):

    frame_index = [clip_len-1, clip_len-1+stride, ...]   (all < L)

Step t is embedded from the `clip_len` consecutive source frames ending at frame_index[t]
(native fps, frames frame_index[t]-clip_len+1 .. frame_index[t]). With the defaults
(clip_len=8, stride=6, 30 fps source) that is 5 latent steps per second, and each clip covers the
motion since the previous step plus two frames of overlap.

Action alignment
----------------
LeRobot's `action` at frame f is the commanded joint target (leader-arm position) recorded at f.
The predictor learns z_{t+1} ~ f(z_t, a_t), so a_t is the command that drives the arm from step t
to step t+1. We use the **commanded target at the next sampled step**:

    a[t] = action[min(frame_index[t] + stride, L - 1)]

For the last step there is no next step; its action is the episode's final action (clamped index).
Downstream windows never use a[T-1] as an input to predict anything inside the episode.

Pooling
-------
Encoder patch tokens ([B, clip_len/2 * 16 * 16, 1024] for ViT-L at 256 px) are mean-pooled to one
vector per step. The input must be 256x256: VJEPA2's RoPE grid is fixed by config.crop_size.

Cache contract (read by data.py / surprise.py)
----------------------------------------------
cache/ep_{episode_index:05d}.pt = {
    "z": float16 [T, D],
    "a": float32 [T, A],
    "meta": {repo_id, episode_index, fps, stride, frame_index, camera_key, task}  (plain Python),
    "thumbs": uint8 [6, 128, 128, 3]  (frames evenly spaced through the episode, same centre
              square crop the encoder sees, resized to 128),
}
plus cache/manifest.json (run config, pinned dataset revision, versions, per-episode encode seconds, and
the source's robot_type / action_dim / action_names / camera_shape from LeRobotEpisodes.describe()).
Every file loads with torch.load(path, weights_only=True).
Files are written atomically (tmp + rename), so a killed run can be resumed: finished episodes
are skipped.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # per-op CPU fallback on Apple GPUs

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODEL = "facebook/vjepa2-vitl-fpc64-256"
DEFAULT_CLIP_LEN = 8
DEFAULT_STRIDE = 6
THUMB_K = 6
THUMB_SIZE = 128
META_KEYS = ("repo_id", "episode_index", "fps", "stride", "frame_index", "camera_key", "task")


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- index logic (pure)

def step_frames(length: int, stride: int, clip_len: int) -> list[int]:
    """Source frame (clip end) for each latent step. Starts at clip_len-1 so clips need no padding.

    Episodes shorter than clip_len get a single step at the last frame (its clip is padded).
    """
    if length <= 0:
        return []
    if stride < 1 or clip_len < 1:
        raise ValueError("stride and clip_len must be >= 1")
    first = min(clip_len - 1, length - 1)
    return list(range(first, length, stride))


def clip_indices(frame_index: list[int], clip_len: int) -> np.ndarray:
    """[T, clip_len] source frames per step: clip_len consecutive frames ending at each step frame.

    Indices below 0 (only for episodes shorter than clip_len) repeat frame 0.
    """
    f = np.asarray(frame_index, dtype=np.int64)[:, None]
    return np.clip(f + np.arange(-clip_len + 1, 1)[None, :], 0, None)


def align_actions(actions: np.ndarray, frame_index: list[int], stride: int) -> np.ndarray:
    """a[t] = commanded target at the next sampled step, action[min(frame_index[t] + stride, L - 1)]."""
    L = len(actions)
    idx = np.minimum(np.asarray(frame_index, dtype=np.int64) + stride, L - 1)
    return np.asarray(actions, dtype=np.float32)[idx]


def thumb_indices(length: int, k: int = THUMB_K) -> list[int]:
    """k source frames evenly spaced from the first to the last frame (repeats if length < k)."""
    return [int(round(x)) for x in np.linspace(0, max(length - 1, 0), k)]


def make_thumbs(frames: torch.Tensor, size: int = THUMB_SIZE) -> torch.Tensor:
    """uint8 [K, 3, H, W] -> uint8 [K, size, size, 3]: centre square crop, antialiased resize."""
    _, _, H, W = frames.shape
    s = min(H, W)
    top, left = (H - s) // 2, (W - s) // 2
    sq = frames[:, :, top:top + s, left:left + s].float()
    out = F.interpolate(sq, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return out.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


# --------------------------------------------------------------------------- cache record

def build_record(z: torch.Tensor, a: np.ndarray | torch.Tensor, meta: dict, thumbs: torch.Tensor) -> dict:
    rec = {
        "z": z.detach().to("cpu", torch.float16).contiguous(),
        "a": torch.as_tensor(np.asarray(a, dtype=np.float32)).contiguous(),
        "meta": {
            "repo_id": str(meta["repo_id"]),
            "episode_index": int(meta["episode_index"]),
            "fps": float(meta["fps"]),
            "stride": int(meta["stride"]),
            "frame_index": [int(x) for x in meta["frame_index"]],
            "camera_key": str(meta["camera_key"]),
            "task": str(meta.get("task") or ""),
        },
        "thumbs": thumbs.to("cpu", torch.uint8).contiguous(),
    }
    validate_record(rec)
    return rec


def validate_record(rec: dict) -> None:
    """Raise ValueError if rec breaks the cache contract."""
    z, a, meta, th = rec.get("z"), rec.get("a"), rec.get("meta"), rec.get("thumbs")
    if not (isinstance(z, torch.Tensor) and z.dtype == torch.float16 and z.ndim == 2):
        raise ValueError("z must be float16 [T, D]")
    if not (isinstance(a, torch.Tensor) and a.dtype == torch.float32 and a.ndim == 2):
        raise ValueError("a must be float32 [T, A]")
    if a.shape[0] != z.shape[0] or z.shape[0] < 1:
        raise ValueError(f"z and a must share T >= 1, got {tuple(z.shape)} vs {tuple(a.shape)}")
    if not (isinstance(th, torch.Tensor) and th.dtype == torch.uint8 and tuple(th.shape) == (THUMB_K, THUMB_SIZE, THUMB_SIZE, 3)):
        raise ValueError(f"thumbs must be uint8 [{THUMB_K}, {THUMB_SIZE}, {THUMB_SIZE}, 3]")
    if not isinstance(meta, dict) or set(meta) != set(META_KEYS):
        raise ValueError(f"meta keys must be exactly {META_KEYS}")
    types = {"repo_id": str, "episode_index": int, "fps": float, "stride": int, "frame_index": list, "camera_key": str, "task": str}
    for k, t in types.items():
        if type(meta[k]) is not t:
            raise ValueError(f"meta[{k!r}] must be {t.__name__}, got {type(meta[k]).__name__}")
    if len(meta["frame_index"]) != z.shape[0] or not all(type(x) is int for x in meta["frame_index"]):
        raise ValueError("meta['frame_index'] must be T ints")
    if not torch.isfinite(z.float()).all() or not torch.isfinite(a).all():
        raise ValueError("z / a contain NaN or inf")


def save_record(path: Path, rec: dict) -> None:
    """Atomic save, so an interrupted run never leaves a half-written episode behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(rec, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- encoder

class VJEPA2Encoder:
    """Frozen V-JEPA 2 video encoder (transformers VJEPA2Model, predictor skipped).

    Each latent step is the mean over all encoder patch tokens of one clip.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL, clip_len: int = DEFAULT_CLIP_LEN,
                 device: str | None = None, dtype: torch.dtype = torch.float32):
        from transformers import AutoVideoProcessor, VJEPA2Model

        self.device = pick_device(device)
        self.dtype = dtype
        self.processor = AutoVideoProcessor.from_pretrained(model_id)  # VJEPA2VideoProcessor
        self.model = VJEPA2Model.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa")
        self.model.eval().requires_grad_(False).to(self.device)
        self.clip_len = clip_len
        self.model_id = model_id
        crop = self.processor.crop_size
        self.resolution = int(crop["height"] if isinstance(crop, dict) else crop.height)
        if self.resolution != self.model.config.crop_size:
            raise ValueError("processor crop size must match the model's RoPE grid (config.crop_size)")
        self.dim = self.model.config.hidden_size

    @torch.inference_mode()
    def preprocess(self, frames: torch.Tensor, chunk: int = 64) -> torch.Tensor:
        """uint8 [N, 3, H, W] -> float32 [N, 3, R, R] on CPU, via the model's own video processor
        (resize shortest edge to R*256/224, centre crop R, rescale, ImageNet normalise).
        Each frame is processed once even if several clips share it."""
        out = []
        for i in range(0, len(frames), chunk):
            px = self.processor(videos=[frames[i:i + chunk]], return_tensors="pt", device=self.device,
                                do_sample_frames=False)["pixel_values_videos"][0]
            out.append(px.to("cpu", torch.float32))
        return torch.cat(out)

    @torch.inference_mode()
    def encode_clips(self, pixels: torch.Tensor) -> torch.Tensor:
        """float [B, clip_len, 3, R, R] (processed) -> float32 [B, D] mean-pooled patch tokens."""
        x = pixels.to(self.device, self.dtype)
        tokens = self.model(pixel_values_videos=x, skip_predictor=True).last_hidden_state  # [B, N, D]
        return tokens.float().mean(dim=1).cpu()

    @torch.inference_mode()
    def encode_episode(self, frames: torch.Tensor, clips: np.ndarray, batch: int = 8) -> torch.Tensor:
        """frames: uint8 [N, 3, H, W]; clips: [T, clip_len] row indices into `frames`.
        Returns float32 [T, D]."""
        return self.encode_pixels(self.preprocess(frames), clips, batch)

    @torch.inference_mode()
    def encode_pixels(self, px: torch.Tensor, clips: np.ndarray, batch: int = 8) -> torch.Tensor:
        """Like encode_episode, but `px` is already preprocessed: float32 [N, 3, R, R]."""
        out = []
        for i in range(0, len(clips), batch):
            idx = torch.as_tensor(clips[i:i + batch])
            out.append(self.encode_clips(px[idx]))
        return torch.cat(out)


# --------------------------------------------------------------------------- LeRobot adapter

class LeRobotEpisodes:
    """Per-episode access to a LeRobot v3.0 dataset (lerobot 0.7.x) without LeRobotDataset.__getitem__.

    Uses LeRobotDatasetMetadata for the episode table, reads one episode's actions straight from
    its parquet file, and decodes only the needed frames of one camera with lerobot's own
    `decode_video_frames` (torchcodec). Downloads only data/ and the chosen camera's videos.
    """

    def __init__(self, repo_id: str, camera_key: str | None = None, revision: str | None = None,
                 video_backend: str | None = None, tolerance_s: float = 1e-4):
        from huggingface_hub import snapshot_download
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
        from lerobot.utils.constants import HF_LEROBOT_HUB_CACHE

        self.meta = LeRobotDatasetMetadata(repo_id, revision=revision)
        if not self.meta.video_keys:
            raise ValueError(f"{repo_id} has no video features")
        self.camera_key = camera_key or self.meta.video_keys[0]
        if self.camera_key not in self.meta.video_keys:
            raise ValueError(f"camera {self.camera_key!r} not in {self.meta.video_keys}")
        self.repo_id = repo_id
        self.revision = self.meta.revision
        root = Path(snapshot_download(
            repo_id, repo_type="dataset", revision=self.revision, cache_dir=HF_LEROBOT_HUB_CACHE,
            allow_patterns=["meta/**", "data/**", f"videos/{self.camera_key}/**"],
        ))
        self.root = root
        self.revision_sha = root.name if root.parent.name == "snapshots" else None
        self.fps = float(self.meta.fps)
        self.video_backend = video_backend
        self.tolerance_s = tolerance_s
        eps = self.meta.episodes
        self._rows = {int(e["episode_index"]): e for e in eps}

    @property
    def episode_indices(self) -> list[int]:
        return sorted(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def length(self, ep: int) -> int:
        return int(self._rows[ep]["length"])

    def task(self, ep: int) -> str:
        tasks = self._rows[ep].get("tasks") or []
        return " | ".join(str(t) for t in tasks)

    def table(self, ep: int) -> dict[str, np.ndarray]:
        """This episode's rows (frame_index, timestamp, action) from its parquet file, sorted."""
        import pyarrow.parquet as pq

        path = self.root / self.meta.get_data_file_path(ep)
        t = pq.read_table(path, columns=["episode_index", "frame_index", "timestamp", "action"],
                          filters=[("episode_index", "=", ep)])
        fi = np.asarray(t.column("frame_index").to_numpy(), dtype=np.int64)
        order = np.argsort(fi)
        actions = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32)[order]
        out = {"frame_index": fi[order], "timestamp": np.asarray(t.column("timestamp").to_numpy(), dtype=np.float64)[order],
               "action": actions}
        if len(fi) != self.length(ep) or not np.array_equal(out["frame_index"], np.arange(len(fi))):
            raise ValueError(f"episode {ep}: parquet rows do not match length {self.length(ep)}")
        return out

    def frames(self, ep: int, frame_ids: list[int], timestamps: np.ndarray) -> torch.Tensor:
        """uint8 [N, 3, H, W] for the given source frames of this episode's camera."""
        from lerobot.datasets.video_utils import decode_video_frames

        row = self._rows[ep]
        path = self.root / self.meta.get_video_file_path(ep, self.camera_key)
        shift = float(row[f"videos/{self.camera_key}/from_timestamp"])
        ts = [shift + float(timestamps[f]) for f in frame_ids]
        return decode_video_frames(path, ts, self.tolerance_s, backend=self.video_backend, return_uint8=True)

    def describe(self) -> dict:
        """Plain-JSON facts about the source for manifest.json (robot, action layout, camera)."""
        act = self.meta.features.get("action", {})
        cam = self.meta.features.get(self.camera_key, {})
        names = act.get("names")
        if isinstance(names, dict):  # some datasets nest names, e.g. {"motors": [...]}
            names = next(iter(names.values()), None)
        return {
            "robot_type": str(self.meta.robot_type or ""),
            "codebase_version": str(self.meta.info.get("codebase_version", "")),
            "action_dim": int(np.prod(act.get("shape", (0,)))),
            "action_names": [str(n) for n in names] if isinstance(names, (list, tuple)) else None,
            "camera_shape": [int(x) for x in cam.get("shape", ())],
            "video_keys": [str(k) for k in self.meta.video_keys],
            "dataset_total_frames": int(self.meta.total_frames),
        }


# --------------------------------------------------------------------------- driver

DECODE_CHUNK = 64  # frames decoded at once; equals VJEPA2Encoder.preprocess's chunk, so output is unchanged


def cache_episode(src: LeRobotEpisodes, enc: VJEPA2Encoder, ep: int, stride: int, batch: int) -> dict:
    tab = src.table(ep)
    L = len(tab["action"])
    fidx = step_frames(L, stride, enc.clip_len)
    clips = clip_indices(fidx, enc.clip_len)
    thumbs_at = thumb_indices(L)
    needed = sorted(set(clips.ravel().tolist()) | set(thumbs_at))
    row_of = {f: i for i, f in enumerate(needed)}
    # Decode and preprocess in chunks so a long high-resolution episode (e.g. 645 frames at 720p,
    # ~1.8 GB as uint8) never sits in memory whole; only the 256 px processed frames are kept.
    px, thumb_frames, want = [], {}, set(thumbs_at)
    for i in range(0, len(needed), DECODE_CHUNK):
        ids = needed[i:i + DECODE_CHUNK]
        frames = src.frames(ep, ids, tab["timestamp"])
        px.append(enc.preprocess(frames))
        thumb_frames.update({f: frames[j].clone() for j, f in enumerate(ids) if f in want})
        del frames
    z = enc.encode_pixels(torch.cat(px), np.vectorize(row_of.__getitem__)(clips), batch=batch)
    del px
    thumbs = make_thumbs(torch.stack([thumb_frames[f] for f in thumbs_at]))
    a = align_actions(tab["action"], fidx, stride)
    meta = {"repo_id": src.repo_id, "episode_index": ep, "fps": src.fps, "stride": stride,
            "frame_index": fidx, "camera_key": src.camera_key, "task": src.task(ep)}
    return build_record(z, a, meta, thumbs)


def _versions() -> dict:
    import importlib.metadata as im
    out = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "lerobot", "torchcodec"):
        try:
            out[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            pass
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo-id", required=True)
    p.add_argument("--camera-key", default=None, help="default: the dataset's first video key")
    p.add_argument("--revision", default=None, help="dataset revision (default: lerobot's resolution)")
    p.add_argument("--model-id", default=DEFAULT_MODEL)
    p.add_argument("--clip-len", type=int, default=DEFAULT_CLIP_LEN)
    p.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--episodes", type=int, nargs="*", default=None, help="subset of episode indices")
    p.add_argument("--limit", type=int, default=None, help="cache at most this many new episodes")
    p.add_argument("--out", type=Path, default=Path("cache"))
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    src = LeRobotEpisodes(args.repo_id, args.camera_key, args.revision)
    enc = VJEPA2Encoder(args.model_id, args.clip_len, args.device, getattr(torch, args.dtype))

    config = {"repo_id": args.repo_id, "model_id": args.model_id, "clip_len": args.clip_len,
              "stride": args.stride, "resolution": enc.resolution, "camera_key": src.camera_key}
    mpath = args.out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    for k, v in config.items():
        if k in manifest and manifest[k] != v:
            raise SystemExit(f"{mpath} has {k}={manifest[k]!r} but this run uses {v!r}; use a fresh --out")
    manifest.update(config)
    manifest.update({
        "device": enc.device, "dtype": args.dtype, "fps": src.fps,
        "latent_hz": src.fps / args.stride, "dataset_revision": src.revision,
        "dataset_revision_sha": src.revision_sha, "z_dim": enc.dim,
        "pooling": "mean over all encoder patch tokens",
        "action_alignment": "a[t] = action[min(frame_index[t] + stride, L - 1)] (commanded target at next step)",
        "clip_frames": "clip_len consecutive source frames ending at frame_index[t]",
        "dataset_episodes": len(src), "versions": _versions(),
        **src.describe(),
    })
    secs: dict[str, float] = manifest.setdefault("encode_seconds", {})

    def write_manifest() -> None:
        done = sorted(args.out.glob("ep_*.pt"))
        manifest["n_episodes"] = len(done)
        vals = list(secs.values())
        manifest["encode_seconds_per_episode_mean"] = float(np.mean(vals)) if vals else None
        manifest["encode_seconds_total"] = float(np.sum(vals)) if vals else 0.0
        tmp = mpath.with_name(mpath.name + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp, mpath)

    todo = args.episodes if args.episodes is not None else src.episode_indices
    done_now = 0
    for ep in todo:
        path = args.out / f"ep_{ep:05d}.pt"
        if path.exists():
            continue
        if args.limit is not None and done_now >= args.limit:
            break
        t0 = time.time()
        rec = cache_episode(src, enc, ep, args.stride, args.batch)
        save_record(path, rec)
        dt = time.time() - t0
        secs[str(ep)] = round(dt, 3)
        done_now += 1
        write_manifest()
        print(f"episode {ep}: {src.length(ep)} frames -> z {tuple(rec['z'].shape)} a {tuple(rec['a'].shape)} "
              f"in {dt:.1f}s", flush=True)
    write_manifest()
    print(f"done: {manifest['n_episodes']} episodes cached in {args.out}", flush=True)


if __name__ == "__main__":
    main()
