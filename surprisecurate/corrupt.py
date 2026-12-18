"""Planted corruption for the dose-response study: copies of a clean cache with known bad POOL episodes.

    python -m surprisecurate.corrupt --cache cache --split results/split.json --out cache_planted \
        --levels 0 0.1 0.2 0.4 --seed 0

writes cache_planted/p00, p10, p20, p40. Each is a full cache (same episode ids, same file format)
plus manifest.json (the source manifest with a "planted" section) and corruption.json:

    {"level": 0.2, "split": "results/split.json", "seed": 0,
     "episodes": {"ep_00012": {"type": ..., "params": {...}}, ...}}

Which episodes, and how
-----------------------
- Only POOL episodes are corrupted. A level is a fraction of the pool (0.1 of 80 = 8 episodes).
- The pool is shuffled once with the seed; level L corrupts the first round(L * n_pool) episodes of
  that order, so the levels are nested (p10 ⊂ p20 ⊂ p40). Types are dealt round-robin along the same
  order, so every prefix is balanced to within one episode, and an episode's type and params never
  depend on the level.
- Every file that is not corrupted (all TEST episodes, all of p00) is a byte-identical copy of the
  source file. Only corrupted episodes carry meta["corruption"] = {"type", "params"}; read it with
  meta.get("corruption"), which is None for clean episodes. (features.validate_record requires the meta
  keys to be exactly META_KEYS, so it rejects corrupted records; use validate_planted_record.)

The three types
---------------
frozen_camera
    The real video is decoded and source frames [freeze_from_frame, freeze_to_frame) are all replaced
    by frame freeze_from_frame (the camera hangs on one image, then recovers). The span covers a
    seeded 30-60% of the encoded frames (0 .. frame_index[-1]). The episode is then re-encoded with the
    source cache's encoder settings (model, clip_len, stride, batch, dtype), so the latents are real
    V-JEPA 2 outputs of frozen video. Actions are the clean cache's actions, unchanged. Thumbs come
    from the frozen frames.
mismatched_actions
    Latents and thumbs untouched. Actions are another pool episode's action sequence, truncated to T
    (the donor is drawn from pool episodes with T_donor >= T, so no resampling or padding; if there is
    none, the longest other episode is used and its last action is held for the missing steps, recorded
    as pad_steps). Absolute joint targets from a different demo of the same task: plausible on their
    own, wrong for this video.
swapped_clip
    From a seeded cut step c (30-70% of T), z[c:] is a donor pool episode's z[c:T] (same step indices,
    so the same time since the start); actions stay the original ones. Donors have T_donor >= T (else
    the longest other episode, end-aligned: donor_from_step = T_donor - (T - c)). Done in latent space:
    in a true video splice the first post-cut clip (8 frames) would mix frames of both videos, here
    step c is purely the donor's, so only that one boundary step differs from a real splice.
    Thumbs k with k/(K-1) >= c/T are the donor's thumb k (thumbs are a picture aid only; the donor
    thumb is at the donor's own relative time, not exactly the matching frame).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

TYPES = ("frozen_camera", "mismatched_actions", "swapped_clip")
FREEZE_FRAC = (0.3, 0.6)
CUT_FRAC = (0.3, 0.7)
REENCODE_DIR = "_frozen_reencoded"


# --------------------------------------------------------------------------- planning (pure)

def level_name(level: float) -> str:
    return f"p{round(level * 100):02d}"


def n_corrupt(level: float, n_pool: int) -> int:
    return int(round(level * n_pool))


def plan_order(pool: list[str], seed: int) -> tuple[list[str], list[str]]:
    """(pool in corruption order, type of each position). Prefixes of this order are the levels."""
    order = sorted(pool)
    random.Random(f"planted-order-{seed}").shuffle(order)
    types = list(TYPES)
    random.Random(f"planted-types-{seed}").shuffle(types)
    return order, [types[k % len(types)] for k in range(len(order))]


def _rng(seed: int, eid: str) -> random.Random:
    return random.Random(f"planted-params-{seed}-{eid}")


def _pick_donor(rng: random.Random, eid: str, T: int, lengths: dict[str, int]) -> tuple[str, bool]:
    """Donor from the pool with T_donor >= T; else the longest other episode. Returns (id, long_enough)."""
    others = sorted(i for i in lengths if i != eid)
    if not others:
        raise ValueError("need at least two pool episodes for a donor")
    ok = [i for i in others if lengths[i] >= T]
    if ok:
        return rng.choice(ok), True
    longest = max(lengths[i] for i in others)
    return rng.choice([i for i in others if lengths[i] == longest]), False


def frozen_params(rng: random.Random, frame_index: list[int], clip_len: int) -> dict:
    """Seeded contiguous freeze span over the encoded frames 0 .. frame_index[-1]."""
    L = int(frame_index[-1]) + 1
    frac = rng.uniform(*FREEZE_FRAC)
    n = max(1, min(L, int(round(frac * L))))
    start = rng.randint(0, L - n)
    stop = start + n
    fully = [t for t, f in enumerate(frame_index) if f - clip_len + 1 >= start and f < stop]
    return {"freeze_from_frame": start, "freeze_to_frame": stop, "held_frame": start,
            "frac_of_encoded_frames": round(n / L, 4), "encoded_frames": L,
            "fully_frozen_steps": [fully[0], fully[-1] + 1] if fully else [0, 0]}


def mismatched_params(rng: random.Random, eid: str, T: int, lengths: dict[str, int]) -> dict:
    donor, long_enough = _pick_donor(rng, eid, T, lengths)
    return {"donor": donor, "donor_T": lengths[donor], "mode": "truncate",
            "pad_steps": 0 if long_enough else T - lengths[donor]}


def swapped_params(rng: random.Random, eid: str, T: int, lengths: dict[str, int], n_thumbs: int = 6) -> dict:
    lo, hi = math.ceil(CUT_FRAC[0] * T), math.floor(CUT_FRAC[1] * T)
    c = rng.randint(max(1, lo), max(1, min(hi, T - 1)))
    donor, long_enough = _pick_donor(rng, eid, T, lengths)
    Td = lengths[donor]
    d0 = c if long_enough else Td - (T - c)
    if d0 < 0:
        raise ValueError(f"{eid}: donor {donor} (T={Td}) too short for a cut at {c} of {T}")
    return {"cut_step": c, "donor": donor, "donor_T": Td, "donor_from_step": d0,
            "donor_to_step": d0 + T - c, "alignment": "same_step" if long_enough else "end_aligned",
            "thumbs_from_donor": donor_thumb_ids(c, T, n_thumbs)}


def donor_thumb_ids(c: int, T: int, K: int) -> list[int]:
    """Thumb k (at relative time k/(K-1)) comes from the donor if it lies at or after the cut (c/T)."""
    return [k for k in range(K) if k / max(K - 1, 1) >= c / T]


def plan_corruption(pool: list[str], lengths: dict[str, int], frame_index: dict[str, list[int]],
                    seed: int, max_level: float, clip_len: int) -> list[tuple[str, dict]]:
    """[(id, {"type", "params"})] in corruption order, for the first round(max_level * n_pool) episodes.

    lengths / frame_index cover the pool (donors come from the pool only).
    """
    order, types = plan_order(pool, seed)
    pool_len = {i: lengths[i] for i in pool}
    out = []
    for eid, typ in list(zip(order, types))[: n_corrupt(max_level, len(pool))]:
        rng = _rng(seed, eid)
        T = pool_len[eid]
        if typ == "frozen_camera":
            params = frozen_params(rng, frame_index[eid], clip_len)
        elif typ == "mismatched_actions":
            params = mismatched_params(rng, eid, T, pool_len)
        else:
            params = swapped_params(rng, eid, T, pool_len)
        out.append((eid, {"type": typ, "params": params}))
    return out


# --------------------------------------------------------------------------- transforms (pure)

def mismatch_actions(a: torch.Tensor, donor_a: torch.Tensor, params: dict) -> torch.Tensor:
    """Donor actions truncated to len(a); the last donor action is held for pad_steps missing steps."""
    T = len(a)
    out = donor_a[:T].to(torch.float32).clone()
    if len(out) < T:
        out = torch.cat([out, out[-1:].expand(T - len(out), -1)])
    if out.shape != a.shape:
        raise ValueError(f"action shapes differ: {tuple(out.shape)} vs {tuple(a.shape)}")
    return out.contiguous()


def swap_clip(z: torch.Tensor, thumbs: torch.Tensor, donor_z: torch.Tensor, donor_thumbs: torch.Tensor,
              params: dict) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """(z with z[c:] = donor_z[d0:d1], thumbs with late thumbs from the donor, donor thumb indices)."""
    T, c, d0, d1 = len(z), params["cut_step"], params["donor_from_step"], params["donor_to_step"]
    if d1 - d0 != T - c or d0 < 0 or d1 > len(donor_z):
        raise ValueError(f"bad donor segment {d0}:{d1} for cut {c} of {T} (donor T={len(donor_z)})")
    z2 = z.clone()
    z2[c:] = donor_z[d0:d1].to(z.dtype)
    ks = donor_thumb_ids(c, T, len(thumbs))
    th2 = thumbs.clone()
    if ks:
        th2[ks] = donor_thumbs[ks]
    return z2.contiguous(), th2.contiguous(), ks


def freeze_map(f: int, start: int, stop: int) -> int:
    """Source frame actually shown at frame f when the camera hangs on `start` over [start, stop)."""
    return start if start <= f < stop else f


def reencode_frozen(src, enc, ep: int, params: dict, stride: int, batch: int,
                    expect_frame_index: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Decode episode `ep`, freeze the camera over params' span, re-encode exactly like
    features.cache_episode. Returns (z float32 [T, D], thumbs uint8 [K,128,128,3], aligned actions).

    `src` needs table(ep) and frames(ep, ids, timestamps); `enc` needs clip_len and encode_episode.
    """
    from .features import align_actions, clip_indices, make_thumbs, step_frames, thumb_indices

    tab = src.table(ep)
    L = len(tab["action"])
    fidx = step_frames(L, stride, enc.clip_len)
    if expect_frame_index is not None and list(fidx) != list(expect_frame_index):
        raise ValueError(f"episode {ep}: frame_index differs from the clean cache")
    s, e = params["freeze_from_frame"], params["freeze_to_frame"]
    clips = np.vectorize(lambda f: freeze_map(int(f), s, e), otypes=[np.int64])(clip_indices(fidx, enc.clip_len))
    thumbs_at = [freeze_map(f, s, e) for f in thumb_indices(L)]
    needed = sorted(set(clips.ravel().tolist()) | set(thumbs_at))
    row_of = {f: i for i, f in enumerate(needed)}
    frames = src.frames(ep, needed, tab["timestamp"])
    z = enc.encode_episode(frames, np.vectorize(row_of.__getitem__, otypes=[np.int64])(clips), batch=batch)
    thumbs = make_thumbs(frames[[row_of[f] for f in thumbs_at]])
    return z, thumbs, align_actions(tab["action"], fidx, stride)


# --------------------------------------------------------------------------- records

def corrupted_record(clean: dict, z: torch.Tensor, a: torch.Tensor, thumbs: torch.Tensor, spec: dict) -> dict:
    meta = dict(clean["meta"])
    meta["corruption"] = {"type": spec["type"], "params": json.loads(json.dumps(spec["params"]))}
    rec = {"z": z.detach().to("cpu", torch.float16).contiguous(),
           "a": a.detach().to("cpu", torch.float32).contiguous(),
           "meta": meta,
           "thumbs": thumbs.to("cpu", torch.uint8).contiguous()}
    validate_planted_record(rec)
    return rec


def validate_planted_record(rec: dict) -> None:
    """features.validate_record, allowing the extra meta['corruption'] (dict or None)."""
    from .features import validate_record

    meta = rec.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("meta must be a dict")
    corr = meta.get("corruption")
    if corr is not None:
        if not (isinstance(corr, dict) and corr.get("type") in TYPES and isinstance(corr.get("params"), dict)):
            raise ValueError(f"meta['corruption'] must be None or {{type in {TYPES}, params: dict}}")
    validate_record({**rec, "meta": {k: v for k, v in meta.items() if k != "corruption"}})


def _save(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- build

def build_levels(cache: Path, out: Path, split: dict, split_path: str, plan: list[tuple[str, dict]],
                 levels: list[float], seed: int, frozen: dict[str, dict], extra_manifest: dict | None = None) -> None:
    """Assemble one full cache per level. `frozen` maps id -> re-encoded record for frozen_camera ids."""
    cache, out = Path(cache), Path(out)
    ids = sorted(p.stem for p in cache.glob("ep_*.pt"))
    if set(ids) != set(split["pool"]) | set(split["test"]):
        raise ValueError("split does not match the cache")
    n_pool = len(split["pool"])
    src_manifest = json.loads((cache / "manifest.json").read_text()) if (cache / "manifest.json").exists() else {}
    made: dict[str, dict] = {}
    for level in levels:
        k = n_corrupt(level, n_pool)
        if k > len(plan):
            raise ValueError(f"level {level} needs {k} planned episodes, have {len(plan)}")
        chosen = dict(plan[:k])
        d = out / level_name(level)
        d.mkdir(parents=True, exist_ok=True)
        for eid in ids:
            dst = d / f"{eid}.pt"
            if eid not in chosen:
                if not (dst.exists() and dst.stat().st_size == (cache / f"{eid}.pt").stat().st_size
                        and sha256(dst) == sha256(cache / f"{eid}.pt")):
                    tmp = dst.with_name(dst.name + ".tmp")
                    shutil.copyfile(cache / f"{eid}.pt", tmp)
                    os.replace(tmp, dst)
                continue
            if eid not in made:
                made[eid] = make_corrupted(cache, eid, chosen[eid], frozen)
            _save(dst, made[eid])
        for stale in d.glob("ep_*.pt"):
            if stale.stem not in ids:
                stale.unlink()
        counts = {t: sum(1 for s in chosen.values() if s["type"] == t) for t in TYPES}
        _write_json(d / "corruption.json", {"level": level, "split": split_path, "seed": seed,
                                            "episodes": {i: chosen[i] for i in sorted(chosen)}})
        manifest = dict(src_manifest)
        manifest["planted"] = {
            "level": level, "seed": seed, "split": split_path, "source_cache": str(cache),
            "n_pool": n_pool, "n_corrupted": k, "counts": counts,
            "corrupted_ids": sorted(chosen), "corruption_file": "corruption.json",
            "clean_files": "byte-identical copies of the source cache (no meta['corruption'] key)",
            "built_by": "python -m surprisecurate.corrupt", **(extra_manifest or {}),
        }
        _write_json(d / "manifest.json", manifest)
        print(f"{d}: {k} corrupted {counts}", flush=True)


def make_corrupted(cache: Path, eid: str, spec: dict, frozen: dict[str, dict]) -> dict:
    clean = _load(cache / f"{eid}.pt")
    p = spec["params"]
    if spec["type"] == "frozen_camera":
        r = frozen[eid]
        return corrupted_record(clean, r["z"], clean["a"], r["thumbs"], spec)
    donor = _load(cache / f"{p['donor']}.pt")
    if spec["type"] == "mismatched_actions":
        return corrupted_record(clean, clean["z"], mismatch_actions(clean["a"], donor["a"], p), clean["thumbs"], spec)
    z, th, ks = swap_clip(clean["z"], clean["thumbs"], donor["z"], donor["thumbs"], p)
    if ks != p.get("thumbs_from_donor", ks):
        raise ValueError(f"{eid}: thumb indices differ from the plan")
    return corrupted_record(clean, z, clean["a"], th, spec)


def reencode_all(cache: Path, out: Path, plan: list[tuple[str, dict]], manifest: dict, device: str | None,
                 batch: int) -> tuple[dict[str, dict], dict[str, float]]:
    """Re-encode every planned frozen_camera episode once (resumable: staged in out/_frozen_reencoded)."""
    stage = Path(out) / REENCODE_DIR
    stage.mkdir(parents=True, exist_ok=True)
    todo = [(eid, spec) for eid, spec in plan if spec["type"] == "frozen_camera"]
    secs_path = stage / "encode_seconds.json"
    secs = json.loads(secs_path.read_text()) if secs_path.exists() else {}
    recs: dict[str, dict] = {}
    pending = []
    for eid, spec in todo:
        f = stage / f"{eid}.pt"
        if f.exists():
            r = _load(f)
            if r.get("params") == json.loads(json.dumps(spec["params"])):
                recs[eid] = r
                continue
        pending.append((eid, spec))
    if pending:
        from .features import LeRobotEpisodes, VJEPA2Encoder

        rev = manifest.get("dataset_revision_sha") or manifest.get("dataset_revision")
        src = LeRobotEpisodes(manifest["repo_id"], manifest["camera_key"], rev)
        enc = VJEPA2Encoder(manifest["model_id"], int(manifest["clip_len"]), device,
                            getattr(torch, manifest.get("dtype", "float32")))
        if enc.resolution != int(manifest["resolution"]):
            raise SystemExit(f"encoder resolution {enc.resolution} != cache {manifest['resolution']}")
        for eid, spec in pending:
            clean = _load(Path(cache) / f"{eid}.pt")
            ep = int(clean["meta"]["episode_index"])
            t0 = time.time()
            z, thumbs, a = reencode_frozen(src, enc, ep, spec["params"], int(manifest["stride"]), batch,
                                           expect_frame_index=clean["meta"]["frame_index"])
            dt = time.time() - t0
            if not torch.equal(torch.as_tensor(a), clean["a"]):
                raise ValueError(f"{eid}: re-derived actions differ from the clean cache")
            r = {"z": z.to(torch.float16).contiguous(), "thumbs": thumbs.contiguous(),
                 "params": json.loads(json.dumps(spec["params"])), "device": enc.device}
            _save(stage / f"{eid}.pt", r)
            recs[eid] = r
            secs[eid] = round(dt, 3)
            _write_json(secs_path, secs)
            print(f"re-encoded {eid} (T={len(z)}, frames {spec['params']['freeze_from_frame']}-"
                  f"{spec['params']['freeze_to_frame']} frozen) in {dt:.1f}s", flush=True)
    return recs, {e: secs[e] for e, _ in todo if e in secs}


# --------------------------------------------------------------------------- sanity checks

def sanity(cache: Path, out: Path, split: dict, levels: list[float], clip_len: int = 8) -> dict:
    """Measured checks on the built caches (all numbers are L2 norms of fp32-cast fp16 latents)."""
    cache, out = Path(cache), Path(out)
    top = level_name(max(levels))
    corr = json.loads((out / top / "corruption.json").read_text())["episodes"]
    res: dict = {"frozen_camera": {}, "swapped_clip": {}, "mismatched_actions": {}}
    pool_cons = []
    for eid in split["pool"]:
        z = _load(cache / f"{eid}.pt")["z"].float()
        pool_cons.append((z[1:] - z[:-1]).norm(dim=1))
    pool_cons = torch.cat(pool_cons)
    res["pool_consecutive_dist"] = {"median": float(pool_cons.median()), "min": float(pool_cons.min()),
                                    "p01": float(torch.quantile(pool_cons, 0.01))}
    for eid, spec in sorted(corr.items()):
        clean = _load(cache / f"{eid}.pt")
        rec = _load(out / top / f"{eid}.pt")
        validate_planted_record(rec)
        zc, z = clean["z"].float(), rec["z"].float()
        d = (z[1:] - z[:-1]).norm(dim=1)
        dc = (zc[1:] - zc[:-1]).norm(dim=1)
        p = spec["params"]
        if spec["type"] == "frozen_camera":
            a0, a1 = p["fully_frozen_steps"]
            inside = d[a0:a1 - 1]  # pairs (t, t+1) with both clips fully frozen
            fi = clean["meta"]["frame_index"]
            s, e = p["freeze_from_frame"], p["freeze_to_frame"]
            # steps whose whole clip is outside the frozen span: their input frames are unchanged
            untouched = [t for t, f in enumerate(fi) if f < s or f - clip_len + 1 >= e]
            ut = set(untouched)
            outside_mask = torch.tensor([t in ut and t + 1 in ut for t in range(len(d))], dtype=torch.bool)
            res["frozen_camera"][eid] = {
                "T": len(z), "fully_frozen_steps": [a0, a1], "n_frozen_pairs": len(inside),
                "frozen_pairs_frac_of_T-1": round(len(inside) / (len(z) - 1), 4),
                "consec_dist_inside_max": float(inside.max()) if len(inside) else None,
                "consec_dist_inside_mean": float(inside.mean()) if len(inside) else None,
                "consec_dist_same_steps_clean_mean": float(dc[a0:a1 - 1].mean()) if len(inside) else None,
                "consec_dist_outside_mean": float(d[outside_mask].mean()) if outside_mask.any() else None,
                "untouched_steps": len(untouched),
                "untouched_max_abs_diff_vs_clean": float((z[untouched] - zc[untouched]).abs().max()) if untouched else None,
                "untouched_max_l2_vs_clean": float((z[untouched] - zc[untouched]).norm(dim=1).max()) if untouched else None,
                "actions_identical": bool(torch.equal(rec["a"], clean["a"])),
            }
        elif spec["type"] == "swapped_clip":
            c = p["cut_step"]
            rest = torch.cat([d[:c - 1], d[c:]])
            res["swapped_clip"][eid] = {
                "T": len(z), "cut_step": c, "donor": p["donor"],
                "jump_at_cut": float(d[c - 1]), "clean_dist_at_cut": float(dc[c - 1]),
                "other_steps_median": float(rest.median()), "other_steps_max": float(rest.max()),
                "jump_over_median": float(d[c - 1] / rest.median()),
                "actions_identical": bool(torch.equal(rec["a"], clean["a"])),
                "pre_cut_identical": bool(torch.equal(rec["z"][:c], clean["z"][:c])),
            }
        else:
            res["mismatched_actions"][eid] = {
                "donor": p["donor"],
                "z_bit_identical": bool(torch.equal(rec["z"], clean["z"])),
                "thumbs_identical": bool(torch.equal(rec["thumbs"], clean["thumbs"])),
                "action_mean_abs_diff_vs_clean": float((rec["a"] - clean["a"]).abs().mean()),
            }
    # TEST episodes and clean pool episodes: byte-identical at every level
    nonident = []
    for level in levels:
        d = out / level_name(level)
        chosen = json.loads((d / "corruption.json").read_text())["episodes"]
        for f in sorted(cache.glob("ep_*.pt")):
            if f.stem in chosen:
                continue
            if sha256(d / f.name) != sha256(f):
                nonident.append(f"{level_name(level)}/{f.name}")
    res["clean_files_not_byte_identical"] = nonident
    return res


# --------------------------------------------------------------------------- CLI

def main() -> None:
    from .data import read_split

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--split", type=Path, default=Path("results/split.json"))
    p.add_argument("--out", type=Path, default=Path("cache_planted"))
    p.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.4])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=None, help="encode batch (default: 8, as the v1 cache)")
    p.add_argument("--plan-only", action="store_true", help="print the plan and exit")
    p.add_argument("--no-check", action="store_true")
    args = p.parse_args()

    split = read_split(args.split, args.cache)
    manifest = json.loads((args.cache / "manifest.json").read_text())
    clip_len = int(manifest["clip_len"])
    lengths, fidx = {}, {}
    for eid in split["pool"]:
        m = _load(args.cache / f"{eid}.pt")
        lengths[eid], fidx[eid] = int(m["z"].shape[0]), m["meta"]["frame_index"]
    plan = plan_corruption(split["pool"], lengths, fidx, args.seed, max(args.levels), clip_len)
    for lv in sorted(args.levels):
        k = n_corrupt(lv, len(split["pool"]))
        print(f"{level_name(lv)}: {k} -> " + ", ".join(f"{e}:{s['type']}" for e, s in plan[:k]))
    if args.plan_only:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.batch or 8
    t0 = time.time()
    frozen, secs = reencode_all(args.cache, args.out, plan, manifest, args.device, batch)
    reencode = {"reencode_seconds": secs, "reencode_seconds_total": round(sum(secs.values()), 3),
                "reencode_settings": {k: manifest.get(k) for k in ("model_id", "clip_len", "stride", "resolution",
                                                                     "camera_key", "dtype", "dataset_revision_sha")}
                                     | {"batch": batch},
                "freeze_frac_range": list(FREEZE_FRAC), "cut_frac_range": list(CUT_FRAC),
                "mismatched_actions_mode": "donor actions truncated to T (donor T >= T)",
                "swapped_clip_mode": "latent-space splice, same step indices (donor T >= T)"}
    build_levels(args.cache, args.out, split, str(args.split), plan, sorted(args.levels), args.seed, frozen, reencode)
    print(f"built {len(args.levels)} levels in {time.time() - t0:.1f}s "
          f"(re-encode {reencode['reencode_seconds_total']:.1f}s over {len(secs)} episodes)", flush=True)
    if not args.no_check:
        res = sanity(args.cache, args.out, split, sorted(args.levels), clip_len)
        _write_json(args.out / "sanity.json", res)
        print(f"wrote {args.out / 'sanity.json'}", flush=True)


if __name__ == "__main__":
    main()
