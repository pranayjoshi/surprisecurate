# Real dirty data: `wenyixu101/so101-pick-and-place`

v1 ran on `RoboColosseum/so101-stack-cubes`, a clean dataset, and surprise was not separable from random. This phase needs a public dataset whose defects are in the content: what the camera saw and what the arm was commanded to do. I chose this one because it is the only real SO-101 dataset in Physlint's audits that Physlint flagged for a content-level defect, and the flagged defect shows up in the fixed top camera.

Its defects are milder than "broken episodes", and that should shape expectations for the experiment:

- **Every episode:** the top camera repeats frames and lags the arm by about 0.2-0.3 s.
- **A few episodes stand out:** one with a drifting video lag (24), one long idle start (11) and one unusually long episode (35, 645 frames against a median of 356).
- **Physlint's own per-episode flags are noisy.** Details below.

| | |
|---|---|
| Repo | [`wenyixu101/so101-pick-and-place`](https://huggingface.co/datasets/wenyixu101/so101-pick-and-place) |
| Revision | `1dec6e13f0273e1ad9729215771fffafa16b710e` (`main` on 2026-12-17; the same revision Physlint audited) |
| Format | LeRobot v3.0, so it loads with lerobot 0.7.1 and no extra reader |
| Robot | Physical SO-101 follower driven by an SO-101 leader arm (human teleoperation); `robot_type` `so_follower` |
| Task | One task: "Pick up the object and place it on the target." The object and target positions vary between episodes |
| Size | 50 episodes, 18,250 frames at 25 fps (12 min 10 s). Episodes are 255 to 645 frames long (median 356) |
| Cameras | `observation.images.top`: fixed external camera, 1280x720. `observation.images.wrist`: 640x480 |
| Action | 6-D commanded joint targets in degrees: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` (`.pos`) |
| License | CC-BY-4.0 |

The dataset card says the episodes are "successful human demonstrations retained after manual episode review". The defects below are capture defects that survived that review, not failed grasps.

## Checking the "5 of 10 failed" claim

The claim comes from Physlint's compatibility survey, `validation/reports/lerobot-survey-2026-08-30/summary.json`. That file reports `checked: 10, checked_passed: 5, checked_failed: 5`, so the count is right. What failed matters more than the count, though:

| Dataset | Survey result | What failed | Physlint's own classification (`docs/validation/compatibility-survey.md`) |
|---|---|---|---|
| `lerobot/pusht` | fail | `video.frozen_frames`, 50 findings (capped) | Likely false positive: low-texture 2D sim |
| `wenyixu101/ur10e-robotiq-2f85` | fail | `video.frozen_frames`, 4 findings | Review: four ~1 s holds; possible sim hold |
| `wenyixu101/so101-pick-and-place` | fail | `video.frozen_frames`, 50 findings (capped), all on the wrist camera | Likely false positive: static wrist close-ups |
| `tavis-benchmark/tavis-head-sample-reachy2` | fail | `manifest.required_files`: 3 parquet shards named in the metadata are missing from the Hub; 10 rules errored as a result | Confirmed defect, but metadata only |
| `nvidia/LIBERO_LeRobot_v3` (`libero_spatial`) | fail | `video.frozen_frames`, 1 finding (6 frames at an episode start) | Review |
| `lerobot/xarm_lift_medium`, `lerobot/unitreeh1_two_robot_greeting`, `lerobot/svla_so100_pickplace`, `macrodata/aloha_static_battery_ep000_004`, `vietnguyen28/lekiwi_go2` | pass | – | – |

- **Four of the five failures come from one rule, `video.frozen_frames`.** Physlint's survey doc calls two of them likely false positives and two "review". The only confirmed defect (Reachy) is missing files, which surprise cannot see.
- **The survey ran Physlint 0.3.0.** `summary.json` says 0.3.0; `survey_manifest.yaml` says 0.3.2.
- **Under the later rule set the failures go away.** The corruption benchmark of 2026-10-31 (`corruption-benchmark-2026-10-31-v2`) reran the same corpus and says "No real dataset fails the default contract". Its clean-corpus table shows every real dataset `passed`, with warnings on some (for example `video.frozen_frames` 18 on `so101-teleop` and 42 on `ur10e-robotiq`).
- **A fairer summary:** 5 of 10 failed Physlint 0.3.0's default contract. One of those failures is a confirmed defect, and it is a metadata defect. The other four are frame-freeze findings that Physlint's authors had not confirmed.

## What Physlint finds in this dataset

### Survey, Physlint 0.3.0 (`check-so101-teleop.json`)

- **Result:** 50 `video.frozen_frames` errors, all on `observation.images.wrist`. The 50-finding cap truncates the list, so episodes after 45 were never reported.
- **Flagged episodes (24):** 2, 3, 5, 7, 11, 12, 14, 15, 16, 18, 20, 21, 22, 23, 26, 32, 34, 35, 40, 41, 42, 43, 44, 45.
- **Where the freezes sit:** many start at frame 0 and last 30 to 125 frames, with `motion_fraction` 0.25 to 0.6. Episode 35 has 13 separate short freezes.
- **Numeric and temporal rules:** all passed.

### Rerun with Physlint 0.5.0 (this phase)

I reran today's Physlint on the same revision, without changing anything in the Physlint repo:

- **Code:** Physlint commit `e93e371`, `src/` on `PYTHONPATH`, in a scratch venv with the `video` extras.
- **Contract:** the default, plus the opt-in `temporal.signal_alignment`, and the 50-finding cap raised on the video rules.
- **Copies:** the report and contract are in `cache_real/so101_teleop/physlint/` (`report-0.5.0.json`, `contract-0.5.0.yaml`).

Overall status is `passed`: 30 rules passed, and 20 findings are all warnings.

- **`video.frozen_frames`: 17 warnings in 16 episodes, all on the top camera.**
  - Episodes: 6, 10, 17, 22, 25, 27, 31, 33, 36, 37, 38, 39, 40, 41, 42, 47.
  - The rule rework in 0.5.0 dropped the old wrist-camera findings.
- **`temporal.signal_alignment` (opt-in, noisy by Physlint's own benchmark): 3 warnings.**
  - Episode 36: top camera +13 frames off the dataset's usual timing.
  - Episode 19: top camera matches the motion better reversed.
  - Episode 42: wrist camera matches the motion better reversed.
- **No numeric findings.** No NaNs, spikes, stuck channels, outlier jumps, duplicate episodes or envelope outliers, and timestamps are exactly 0.04 s apart in every episode.

Flag files in the `rules.py --external-flags` format (`{"ep_00012": true, ...}`) are in `cache_real/so101_teleop/physlint/`:

| File | Episodes flagged |
|---|---|
| `flags_top_frozen_0.5.0.json` | 16 (top-camera freezes) |
| `flags_any_0.5.0.json` | 17 (adds episode 19, so any 0.5.0 warning) |
| `flags_wrist_frozen_0.3.0_capped.json` | 24 (the survey's list, truncated by the cap) |

The 0.5.0 top-camera list and the 0.3.0 wrist list share only episodes 22, 40, 41 and 42.

## Which defects are content-level, and what I checked myself

All of these are in the pixels or in the action-video relation, so a video world model can in principle see them. None of them is a metadata or schema problem.

### 1. Top camera frozen while the arm is commanded to move

I compared the commanded-action path inside each of the 17 flagged ranges with the top-camera frames (my numbers):

- **Short ranges, action moving throughout:** episode 6 frames 160-169, episode 38 frames 152-157, episode 40 frames 34-45 and 70-75, and episode 42 frames 20-27.
  - In these, 73-100% of frames have commanded motion above 0.5 deg/frame. The median for a moving frame in this dataset is 2.55 deg/frame.
  - For episodes 42 and 40 I viewed the frames themselves. The arm does not visibly move over 16 frames while the command moves 3-4.7 deg/frame and the recorded state also changes (state path 12.5 and 15.0 deg).
  - The image starts changing about 7-9 frames after the command does. That matches the lag found in every episode (next point), so these ranges do not stand out from the rest of the dataset.
- **Long ranges at episode start (25-58 frames):** episodes 10, 17, 22, 25, 27, 31, 36 and 39.
  - Only 12-29% of frames in these ranges have commanded motion.
  - Most of the range is the operator not yet moving. Episode 36's commanded action is exactly still for its first 50 frames.
  - In episodes 25 and 36 the image starts changing 7 to 15 frames after the command does. The flagged range ends there.

**The video lags the arm in every episode, flagged or not.** I cross-correlated top-camera pixel change with follower-state speed and with commanded-action speed over each whole episode (`own_lag_top_camera.json`):

| Episodes | Video lag behind state (frames) | Video lag behind command (frames) |
|---|---|---|
| All 50 | median 5 (0.2 s), range 4-17 | median 8 (0.32 s), range 7-21 |
| The 16 Physlint flagged | median 5, range 4-7 | median 8, range 7-10 |
| The 34 unflagged | median 5, range 4-17 | median 8, range 7-21 |

- **What the freeze warnings mostly are:** this constant camera latency, seen where the motion starts. The flagged episodes do not have unusual lag.
- **This is a defect of the whole dataset:** the video and the actions are about 0.2-0.3 s out of sync everywhere. It does not single out individual episodes.

**One episode Physlint did not flag stands out: episode 24.** Its best lag is 17 frames, with the lowest correlation of any episode (0.70). Measured in 130-frame windows, the lag drifts: 11, 6, 6, then 20 frames. Episode 0 stays at 4 frames in every window. Episode 24 is also among the longest episodes (507 frames). This is the clearest per-episode sync defect I found. It rests on this one measurement only.

### 2. Duplicated top-camera frames throughout

The top-camera stream often repeats a frame: frame-to-frame MAD alternates 0.0, ~1.4, 0.0, ~1.4. In other words it behaves like a ~12.5 fps camera written at 25 fps. My scan (MAD < 0.25 on 4x-pooled frames; `own_scan_top_camera.json`) gives these per-episode figures:

| Measure | Median | Range |
|---|---:|---:|
| Near-identical consecutive frames | 22% | 14% to 33% |
| Moving frames (command > 0.5 deg/frame) where the image did not change | 10% | 3% to 29% |

The worst episodes are 15, 3, 47, 6 and 24. This affects every episode a little, so it is not a clean per-episode label.

### 3. Timing offsets

Physlint's `temporal.signal_alignment` reports episode 36's top video as +13 frames off. My whole-episode lag for episode 36 is 6 frames behind the state, inside the normal range, so I could not confirm it. See episode 24 above for the one offset I did measure.

### 4. Wrist camera freezes (the 0.3.0 findings)

- **Status:** if real, these would be content-level too. I did not check them. Physlint's 0.3.0 survey called them likely static close-ups, and 0.5.0 no longer reports them.
- **Not in the main cache:** the main cache uses the top camera, which keeps the setup to one fixed third-person view, so these freezes are not encoded there. `scripts/cache_real_so101_teleop.sh wrist` builds a separate wrist-camera cache.

### What it does not have

- **No numeric defects:** no NaNs, action spikes or timestamp gaps.
- **No failed episodes:** the publisher removed them in review. Episode 35 is the longest at 645 frames, and the 0.3.0 survey found 13 short wrist-camera freezes in it. Episode 11 is idle for its first 119 frames; the median episode starts moving at frame 39.

## Candidates I rejected

- **`wenyixu101/ur10e-robotiq-2f85`:**
  - It is an Isaac Sim dataset that contains only successful episodes, so it is not real dirty data. It also runs at 6 fps.
  - Physlint 0.5.0 (my rerun) flags `video.frozen_frames` in 36 of 55 episodes. With that many, the flags look systematic, not like a per-episode defect.
  - Its downloaded snapshot is in the HF cache if anyone wants it later.
- **`lerobot/pusht`, `nvidia/LIBERO_LeRobot_v3`, `lerobot/xarm_lift_medium`:** simulated.
- **`tavis-benchmark/tavis-head-sample-reachy2`:** the defect is missing files, and the dataset has 10 episodes.
- **`lerobot/svla_so100_pickplace`, `lerobot/svla_so101_pickplace`:** clean in both Physlint runs, apart from five opt-in `signal_alignment` warnings on the latter.
- **`lerobot/unitreeh1_two_robot_greeting`, `vietnguyen28/lekiwi_go2`, `macrodata/aloha_static_battery_ep000_004`:** humanoid, mobile base and 5 episodes respectively.
- **The v2.x screens (Koch, large SO-101 pi0.5, RoboTwin, Reachy kitchen):** Physlint audited only their `info.json`, so there are no content findings to select on.

## The cache

`cache_real/so101_teleop/` (git-ignored) has the same contract as `cache/`: `ep_{i:05d}.pt` with `z` float16 [T, 1024], `a` float32 [T, 6], `meta` and `thumbs`, plus `manifest.json`.

- **Camera:** `observation.images.top`.
- **Encoder settings:** `clip_len` 8, `stride` 5.
  - At 25 fps, stride 5 gives 5 latent steps per second, the same rate as v1 (30 fps, stride 6). Each clip covers 0.32 s.
  - The expected step count is 3,601 over 50 episodes.
- **Actions:** `a[t]` is the commanded joint target at the next step, as in v1.
- **Manifest:** `manifest.json` now also records `robot_type`, `action_dim`, `action_names`, `camera_shape`, `video_keys`, `codebase_version` and `dataset_total_frames`. It also pins `dataset_revision` / `dataset_revision_sha`.

Re-run (resumable):

```bash
scripts/cache_real_so101_teleop.sh          # top camera   -> cache_real/so101_teleop/
scripts/cache_real_so101_teleop.sh wrist    # wrist camera -> cache_real/so101_teleop_wrist/  (optional)
```


## Workarounds and caveats

- **720p memory.** At 1280x720, the longest episode is about 1.8 GB as uint8 frames. `cache_episode` now decodes and preprocesses in 64-frame chunks and keeps only the 256 px processed frames.
  - Chunks of 64 frames are also the size `VJEPA2Encoder.preprocess` already used, so the output is unchanged.
  - Re-encoding v1 episode 96 with the new code gave `z` bit-identical to `cache/ep_00096.pt`, with identical `a`, `thumbs` and `meta`.
- **Centre crop.** The V-JEPA 2 processor resizes the short side and centre-crops a square. On this 16:9 view the crop cuts the left edge of the frame, where the robot base stands. The arm and workspace stay in view (see the thumbs), but the base is mostly outside the crop. v1 had a 4:3 camera, so less was cut.
- **50 episodes, not 60.** No real SO-arm dataset in Physlint's audits has both content-level flags and more episodes. The whole dataset is encoded, so there is no subset to document.
- **Physlint's video rules need extras the Physlint venv lacks.** The 0.5.0 rerun used a separate scratch venv; nothing in the Physlint repo was changed.
- **The wrist cache is not built.** `scripts/cache_real_so101_teleop.sh wrist` is ready, but I did not run it because the machine was swapping heavily.
- **Physlint's flags are warnings with mixed precision.**
  - About half of the 0.5.0 freeze ranges are mostly idle starts.
  - The duplicated-frame pattern is in every episode and is not flagged at all (`video.repeated_frames` passed).
  - So "Physlint-flagged" is a noisy label for this dataset, not ground truth.

## Cache check

Encoded on 2026-12-17 on an M1 Pro (MPS, float32) while other agents ran experiments on the same GPU.

### Encode time

| Measure | Value |
|---|---|
| Wall clock | 14:13 to 16:39 (2 h 26 min), including the stall below and the restart |
| Recorded encode time (`manifest.json` `encode_seconds_total`) | 5,457 s for 3,601 steps (0.66 steps/s) |
| The 47 episodes that ran normally | 2,133 s, 1.57 steps/s |

- **The stall:** episodes 44 to 46 took 361 s, 1,099 s and 1,864 s while system swap was nearly full (11.9 of 13.3 GB). Before them, the process sat at 0% CPU on episode 45 for about 40 minutes.
- **What I did:** I killed the process and restarted it, which is resumable; the restart is noted in `encode.log`. That lost time is not in `encode_seconds`.

### `scripts/check_cache.py`

The v1 cache's numbers are given for comparison.

| | `cache_real/so101_teleop` | v1 `cache/` |
|---|---:|---:|
| Episodes (valid / files) | 50 / 50, no contract errors | 100 / 100 |
| T min / median / max / total | 50 / 70 / 128 / 3,601 | |
| D, A | 1024, 6 | 1024, 6 |
| Non-finite values in z | 0 | |
| Mean over episodes of z std over time | 0.345 (lowest episode 0.291) | 0.329 (lowest 0.305) |
| Consecutive-step distance | 11.52 | 8.77 |
| Random within-episode distance | 19.14 | 18.56 |
| Random cross-episode distance | 25.80 | 19.32 |
| Consecutive / within | 0.60 | 0.47 |
| Consecutive / cross | 0.45 | 0.45 |

- **Latents vary over time:** consecutive steps are closer than random pairs.
- **Episodes are further apart here than in v1:** the cross-episode distance (25.8) is well above the within-episode distance. That fits the card's note that object, target and camera pose vary between episodes.

### Do Physlint's flagged episodes look different?

I compared the 16 episodes in `flags_top_frozen_0.5.0.json` with the other 34 (medians):

| Measure | Flagged (16) | Unflagged (34) |
|---|---:|---:|
| Consecutive-step distance | 11.23 | 11.38 |
| Same, first 10 steps (where most flagged ranges sit) | 13.46 | 13.62 |
| z std over time | 0.353 | 0.348 |
| Correlation of \|dz\| with \|da\| per step | -0.38 | -0.25 |

- **No difference in the latents:** these simple statistics do not separate the two groups.
- **No difference in the thumbs either:** I viewed episodes 11, 24, 35, 36 and 42, and the six thumbs look like ordinary demos. Freezes of under 2 s fall between the thumb frames.
- **What this means for the experiment:** given the lag measurement above, I do not expect surprise to pick out Physlint's flagged episodes specifically.
- **The latents do track my own measurements.** The five episodes with the highest \|dz\|-\|da\| correlation are 3 (+0.10), 15 (+0.06), 47 (+0.02), 44 (+0.02) and 24 (-0.01).
  - Episodes 15, 3 and 47 are the top three in my duplicated-frame scan: 29%, 28% and 23% of moving frames unchanged.
  - Episode 24 is the episode with the drifting lag.
  - This is one statistic, but it points the same way as the pixel-level checks. Those episodes are better candidates for "surprise should notice this" than Physlint's list.
