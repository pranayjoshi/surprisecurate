# SurpriseCurate

- Scoring robot episodes by V-JEPA 2 world-model "surprise" found some bad data: at 40% planted corruption, the curated 40% subsets kept 6.6 of the 32 corrupted episodes on average, against 13.6 for random subsets.
- Test rollout error did not improve: at every corruption level the seed-paired gap to random has a 95% interval that includes zero, and training on all 80 episodes beat every 40% subset.
- Surprise and simple rules catch different defects; on a real teleop dataset, surprise's top 3 episodes matched an independent pixel scan's worst 3.

![Rollout error vs corruption level at 40% kept](figures/dose_response.png)

Write-up (PDF): [docs/writeup.pdf](docs/writeup.pdf) · source: [docs/writeup.md](docs/writeup.md)

## Overview

SurpriseCurate scores robot video episodes by how badly a small world model predicts them ("surprise"), then uses that score to pick a training subset. I tested it on 80 SO-101 cube-stacking episodes with 0 to 40% of them deliberately corrupted, and on a real teleoperation dataset with capture defects.

The result is mostly negative. At 40% corruption, surprise curation kept about half as many corrupted episodes as a random subset of the same size (6.6 against 13.6 of 32, mean over 5 seeds), but test rollout error was not measurably lower: the seed-paired gap to random was -0.0030 with a 95% interval of [-0.0155, +0.0096]. Training on all 80 episodes, corruption included, beat every 40% subset at every corruption level. Surprise and simple rules caught different kinds of bad data. On the real dataset, the three pool episodes surprise ranked highest were the same three that an independent pixel scan had ranked worst.

All numbers below are measured, offline, on one machine (Apple M1 Pro, MPS). Nothing here was run on a robot arm.

## How it works

```
robot episodes (LeRobot, SO-101)
  1. features.py    frozen V-JEPA 2 ViT-L (facebook/vjepa2-vitl-fpc64-256): one 1024-D latent per
                    8-frame clip, 5 latent steps per second, cached to disk once
  2. surprise.py    action-conditioned residual MLP  z_{t+1} = z_t + f(z_t, a_t), trained 5-fold over the pool;
                    each episode's surprise = mean one-step latent L1 under the fold model that never saw it
  3. rules.py       cheap per-episode rules (and optional Physlint flags) as a baseline and a filter
  4. experiment.py  equal-size subsets per method -> retrain -> test rollout L1 at horizons 1-16
  5. plan_eval.py   offline CEM planning on held-out start/goal pairs, scored against recorded actions
```

The predictor has three hidden layers of 1,024 units, trains on 4-step rollouts for at most 1,500 optimiser steps, and stops early on a 10% holdout drawn from inside its own subset. The headline metric is test rollout L1 at horizon 8 (1.6 s), in raw latent units, averaged over 20 held-out test episodes.

The selection rule ("surprise") was fixed before the dose-response runs:

1. Drop the top 5% of pool surprise, on the theory that the extreme tail is broken data.
2. Drop episodes flagged by the rules.
3. Sample the rest without replacement (Efraimidis-Spirakis), with weight equal to the squared rank-percentile of the score. Episodes in the bottom 30% ("boring") get their weight multiplied by 0.25.

The methods compared at each keep fraction (20/40/60/80% of the pool) are `random`, `rules` (drop flagged episodes, then sample at random), `surprise` (the rule above), `surprise_only` (the rule without the flags), `surprise_topk` (an earlier deterministic top-k version of the rule, kept as an ablation) and `full` (the whole pool). Each was run with 5 training seeds. A fixed, seeded 20% test split is never scored, selected from or trained on, and the code asserts this at every step.

The rules are `nonfinite`, `too_short`/`too_long`, `static_arm`, `action_spike`, `frozen_span` (a run of near-zero latent steps) and `latent_jump` (one step larger than 1.25 times the pool's 99th-percentile step). Thresholds are fit on the pool only.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# tests: synthetic data, no downloads (set SURPRISECURATE_NETWORK=1 to also run the real model + dataset test)
python -m pytest tests -q

# cache V-JEPA 2 latents once (resumable; about 40 min on an M1 Pro for 100 episodes)
scripts/cache_latents.sh
#   = python -m surprisecurate.features --repo-id RoboColosseum/so101-stack-cubes \
#       --revision 14dfe1059c1c3be29244612d0f1eb0a03aa78a98 --camera-key observation.images.front --clip-len 8 --stride 6 --batch 8 --out cache/
#     python scripts/check_cache.py --cache cache/

# one experiment: split -> rule flags -> out-of-fold surprise -> subsets -> sweep -> report + charts
scripts/run_v1.sh cache results                            # resumable
scripts/run_v1.sh --synthetic /tmp/synth results_synth/    # same pipeline on a synthetic cache

# 2-process DDP on CPU (macOS needs the loopback address)
torchrun --nproc_per_node=2 --master_addr=127.0.0.1 -m surprisecurate.train --cache cache/ --subset full --out ckpt/full.pt
```

The steps can also be run one at a time (`surprisecurate.surprise`, `.train`, `.evaluate`). External Physlint-style flags go in with `--flags flags.json`, or `--external-flags` on the experiment CLI. The full reproduction of the results below is under [Reproduce](#reproduce).

## Results

### Planted corruption: curation removes bad episodes but test error does not move

I took the 100-episode `RoboColosseum/so101-stack-cubes` dataset (revision `14dfe10`), split it once into 80 pool and 20 test episodes (`results/split.json`), and corrupted 0, 10, 20 or 40% of the pool with three defect types. The levels are nested (p10 inside p20 inside p40), and the test episodes are never touched.

- `frozen_camera`: 30-60% of the frames are replaced by one frozen frame, then the episode is re-encoded through V-JEPA 2.
- `mismatched_actions`: the video is kept and the actions come from another pool episode.
- `swapped_clip`: from a cut at 30-70% of the episode, the latents come from another episode.

Test rollout L1 at horizon 8, keeping 40% of the pool (32 episodes), mean ± sd over 5 seeds (`figures/dose_response.json`):

| Pool corrupted | random | rules | surprise | surprise top-k | surprise only | full pool (80) |
|---|---|---|---|---|---|---|
| 0% | 0.2010 ± 0.0045 | 0.2015 ± 0.0033 | 0.1989 ± 0.0018 | 0.1979 ± 0.0013 | 0.1997 ± 0.0027 | 0.1716 ± 0.0023 |
| 10% | 0.2070 ± 0.0061 | 0.2073 ± 0.0036 | 0.2075 ± 0.0021 | 0.2087 ± 0.0049 | 0.2071 ± 0.0046 | 0.1789 ± 0.0040 |
| 20% | 0.2099 ± 0.0048 | 0.2118 ± 0.0049 | 0.2100 ± 0.0033 | 0.2101 ± 0.0024 | 0.2092 ± 0.0045 | 0.1882 ± 0.0026 |
| 40% | 0.2210 ± 0.0089 | 0.2221 ± 0.0071 | 0.2181 ± 0.0026 | 0.2145 ± 0.0015 | 0.2175 ± 0.0026 | 0.2024 ± 0.0043 |
| Corrupted episodes kept at 40% (of 32) | 13.6 | 8.2 | 6.6 | 6.0 | 7.2 | 32 |

![Seed-paired gap to random](figures/dose_response_gap.png)

Every seed-paired gap to random has a 95% interval that includes zero, at every level. At 40% corruption the gaps are -0.0030 [-0.0155, +0.0096] for surprise, -0.0066 [-0.0186, +0.0055] for top-k, -0.0036 [-0.0137, +0.0066] for surprise only and +0.0010 [-0.0067, +0.0087] for rules. The full pool, trained on 32 corrupted episodes, still has lower error (0.2024) than any 40% subset, including the ones with the least corruption. At this scale, more data mattered more than cleaner data.

Test error from the surprise subsets varied less across seeds: at 40% corruption the sd is 0.0026 for surprise and 0.0015 for top-k against 0.0089 for random. Part of this is that the surprise subsets vary less from seed to seed (mean pairwise Jaccard 0.56 against 0.25 for random), and the top-k subset is identical for every seed.

### Detection by type: surprise and rules catch different defects

How well does out-of-fold surprise rank each corrupted type above the clean episodes (AUROC; 0.5 is chance), and what do the rules catch (`detection` in `results_pXX/report.json`)?

| Pool corrupted | Surprise AUROC: frozen / mismatched / swapped / all | Rule recall: frozen / mismatched / swapped | Rule precision |
|---|---|---|---|
| 10% (3 / 3 / 2 episodes) | 0.33 / 0.91 / 0.22 / 0.52 | 1.0 / 0 / 0 | 0.75 (3 of 4) |
| 20% (5 / 6 / 5) | 0.20 / 0.79 / 0.54 / 0.53 | 1.0 / 0 / 0.2 | 0.86 (6 of 7) |
| 40% (11 / 11 / 10) | 0.00 / 0.59 / 0.34 / 0.31 | 1.0 / 0 / 0.3 | 0.93 (14 of 15) |

![Detection AUROC by corruption type](figures/detection.png)

Surprise is the only signal that sees mismatched actions, where the video is a real demo and the actions are a real demo, just not the same one. No rule caught any of them. The rules caught every frozen camera, and the same single clean episode (`ep_00081`, a `latent_jump`) is their only false positive at every level.

Frozen and spliced clips score *below* the clean episodes: a frozen stretch is easy to predict. At 40% corruption all 11 frozen episodes sit in the bottom 30% "boring" band (`figures/writeup_numbers.json`). So the part of the rule that removes them is the down-weighting of boring episodes, and the top-5% drop does little. Surprise-only, with no rule flags, still dropped every frozen episode at 40%. Surprise AUROC also falls as corruption rises, probably because the out-of-fold models that produce the scores are themselves trained on more corrupted data.

### Clean data: no separation at any keep fraction

On the uncorrupted pool (p00) the five subset methods are within about one sd of each other at every keep fraction, and no method gets near the full pool.

![Data kept vs rollout error, clean pool](figures/clean_data_kept_vs_rollout_error.png)

For reference, copying the last latent forward scores 0.365 at horizon 8; the full-pool predictor scores 0.172. On this pool the rules flag only `ep_00081`, so `rules` is random sampling minus one episode. Physlint 0.5.0 flagged none of the 100 episodes (`results_flags/`).

### Real messy data: surprise found the worst episodes, but curation still did not help

The second dataset is `wenyixu101/so101-pick-and-place` (revision `1dec6e1`), 50 real SO-101 teleoperation episodes. I picked it from my own Physlint audits because it is the only real SO-arm dataset there flagged for a content-level defect. [docs/real_dataset.md](docs/real_dataset.md) covers the selection and the defects in detail. In short, the top camera repeats frames and lags the arm by about 0.2-0.3 s in every episode, and a few episodes are worse than the rest.

Before looking at any surprise score, I ran my own pixel scan: for each episode, the share of frames where the arm was commanded to move but the top-camera image did not change. The worst five were episodes 15, 3, 47, 6 and 24.

With a 40 pool / 10 test split, out-of-fold surprise ranked `ep_00003`, `ep_00047` and `ep_00015` first, second and third. Those are the top three of the pixel scan within the pool. `ep_00006` landed in the test split, so it was never scored. `ep_00024`, the episode with a drifting video lag, ranks 12th of 40. Over the whole pool the Spearman correlation between surprise and the pixel scan is 0.40.

![Surprise vs pixel scan on real data](figures/real_teleop_surprise_vs_pixel_scan.png)

Physlint's own per-episode warnings (top-camera freezes, 11 of them in the pool) are a noisy label here. Most of them are idle starts plus the camera lag that every episode has, and they sit low on the surprise ranking (median rank 34 of 40). One of them, `ep_00047`, ranks second.

Finding the worst episodes did not turn into lower test error. At 40% kept (16 episodes), horizon-8 rollout L1 is 0.2673 ± 0.0047 for random, 0.2623 ± 0.0048 for rules, 0.2621 ± 0.0061 for surprise and 0.2638 ± 0.0018 for top-k, against 0.2367 for the full pool and 0.302 for copying the last latent. Of the 32 seed-paired gaps I computed (4 methods, 4 keep fractions, all test episodes or the 5 unflagged ones), 5 have intervals that exclude zero, in both directions, and none of them is the sampled surprise rule. With 32 uncorrected intervals that is about what chance gives. The selection rule also only drops the top 5%, which on 40 episodes is `ep_00003` and `ep_00047`; it keeps `ep_00015` with a high weight.

![Data kept vs rollout error, real data](figures/real_teleop_data_kept_vs_rollout_error.png)

### Offline planning: the full model beats holding still, barely

`plan_eval.py` asks a cross-entropy-method (CEM) planner to get from a test start latent to the latent H steps later. It then compares the planned joint targets with the actions the robot actually recorded (`final_l1`, mean over the 6 action dims, in degrees for the five joints and 0-100 for the gripper). There are 100 pairs per horizon from the 20 clean test episodes.

On clean data at H = 4 (0.8 s), the 80-episode model lands 14.3 ± 0.2 units from the recorded final target. Holding the current action gives 17.2, and the mean pool action gives 19.6 (`results_p00/plan_report.json`). That is the one planning number I would quote, and it has clear limits:

- Models trained on 16 episodes do worse than holding (18.2), whatever selects the 16. At 32 episodes, surprise and random are equal (16.6 each).
- At H = 8 (1.6 s) the mean pool action (17.9) beats the full model (18.8).
- Only 7% of the full model's plans land within 5 units of the recorded target, against 14% for holding, which wins whenever the arm barely moves.
- On the real teleop data, holding (10.2) beats every model at H = 4.

![Offline planning vs data kept](figures/planning_clean.png)

Asked to rank the recorded motion among all same-length test motions, the model does better with more data: mean rank 0.32 with 16 random episodes, 0.24 with 32, 0.19 with 48, 0.15 with 64 and 0.135 with 80 (0 is best, chance is about 0.5). The model learns something about how actions move the scene, and that improves steadily with data. CEM turns only part of that into better plans.

### Galleries

What the rule dropped at 40% kept, seed 0: planted 40% ([figures/planted40_gallery_dropped.png](figures/planted40_gallery_dropped.png)) and real teleop ([figures/real_teleop_gallery_dropped.png](figures/real_teleop_gallery_dropped.png)). Six thumbnails per episode cannot show a 0.2 s lag or repeated frames, so the galleries tell you which episodes went and little about their defects.

## What worked, what didn't

What worked:

- Out-of-fold surprise detects action/video mismatch, which no rule I wrote can see (AUROC 0.91 at 10% corruption with 3 such episodes, 0.79 at 20%, 0.59 at 40%).
- On real data it put the three worst episodes from an independent pixel scan at the top of a 40-episode ranking.
- Rules and surprise fail on different defects, so combining them removed somewhat more corruption than either alone. At 40% corruption the combined rule kept 6.6 corrupted episodes, against 7.2 for surprise alone, 8.2 for rules and 13.6 for random; the per-seed counts overlap, so the gap to surprise alone is small.
- The out-of-fold bookkeeping, the shared split and the seed-paired design made the null result readable: the intervals are wide, but they are measured.

What didn't:

- No curation method beat random on held-out rollout error, on planted or real data, at any keep fraction or corruption level.
- The "drop the most surprising 5%" idea is mostly wrong for these defects. Two of the three planted types make episodes *more* predictable, so they land in the boring band.
- Surprise loses its ability to rank corruption as corruption grows (overall AUROC 0.31 at 40%), because the scoring models learn from the same bad data.
- Throwing away 60% of the data costs more than training on 40% corrupted data. Curation would have to pay for itself against that, and at 80 episodes it does not.
- Planning gains over trivial baselines are small. At H = 4 on clean data the models beat holding only from 32 episodes up, they never beat the mean action at H = 8, and on the real data holding wins at H = 4.

## Caveats

- Tuning leak. I chose the `latent_jump` threshold (k = 1.25 times the pool's 99th-percentile step) after looking at its recall on swaps in latent-space stand-ins of the planted types on clean episodes. That makes the rules' swap recall slightly optimistic.
- Label noise on the real data. Physlint's "5 of 10 datasets failed" survey result was mostly frozen-frame flags that Physlint's own authors later rated likely false positive or "review"; on this dataset its per-episode warnings are mostly idle starts. My pixel scan and lag measurements are one person's checks, done once.
- Tiny scale. The pools have 80 and 40 episodes, the test sets 20 and 10. With 5 seeds the paired intervals are about ±0.01 wide, larger than any effect seen. The ± values cover training seeds only, not uncertainty over test episodes.
- One embodiment and one camera per dataset (SO-101, front or top view), one task per dataset.
- Planting happens in a cached-latent pipeline. Mismatched and swapped episodes are made in latent/action space, and only frozen-camera episodes are re-encoded from video.
- Planning is offline only, scored against recorded actions on held-out pairs. No plan was executed on a robot or in simulation, and the "success" threshold (within 5 units) is a proxy.
- The v1 run (`results/`, 3 seeds, the old top-k rule) is superseded by `results_p00` (5 seeds, sampled rule). It reached the same conclusion: no separation from random on clean data.

## Reproduce

`cache*/`, `results*/` and `logs/` are git-ignored; the commands below regenerate them (so the `results_*/report.json` files cited above are not in the repository; `figures/dose_response.json` and `figures/writeup_numbers.json` are). Everything after latent caching runs on one MPS laptop.

```bash
# 1. clean latents and the canonical 80/20 split (results/split.json)
scripts/cache_latents.sh
scripts/run_v1.sh cache results

# 2. planted caches cache_planted/p00, p10, p20, p40 (re-encodes the frozen_camera episodes)
scripts/make_planted.sh

# 3. one experiment per level on the shared split, with checkpoints for planning
for L in p00 p10 p20 p40; do
  .venv/bin/python -m surprisecurate.experiment --cache cache_planted/$L --split results/split.json \
      --out results_$L --save-ckpts
  .venv/bin/python -m surprisecurate.plan_eval --results results_$L
done
.venv/bin/python -m surprisecurate.dose_response --runs results_p00 results_p10 results_p20 results_p40 \
    --keep 0.4 --horizon 8 --out figures/

# 4. real teleop data (top camera), with Physlint 0.5.0 top-camera freeze warnings as external flags
scripts/cache_real_so101_teleop.sh
.venv/bin/python -m surprisecurate.experiment --cache cache_real/so101_teleop --out results_real_teleop \
    --external-flags data/real_teleop_physlint_flags.json --save-ckpts
.venv/bin/python -m surprisecurate.plan_eval --results results_real_teleop

# 5. write-up figures and derived numbers (figures/writeup_numbers.json)
.venv/bin/python scripts/make_writeup_figures.py
```

The flags file in step 4 is committed at `data/real_teleop_physlint_flags.json`. It lists the 16 episodes in [docs/real_dataset.md](docs/real_dataset.md) (`{"ep_00006": true, ...}`) and came from a Physlint 0.5.0 run in a separate environment. Step 5 also reads my pixel scan, committed at `data/real_teleop_own_scan_top_camera.json`. All plotted numbers are in `figures/dose_response.json`, each `results_*/report.json` and `results_*/plan_report.json`.

A longer write-up is in [docs/writeup.md](docs/writeup.md) ([PDF](docs/writeup.pdf)).

## Notes

- The encoder stays frozen and latents are cached once, so everything after step 1 is cheap.
- `features.py` loads V-JEPA 2 through Hugging Face `transformers` and LeRobot through a thin adapter. Both libraries change their APIs between versions; this was run with torch 2.15, transformers 5.27.1 and lerobot 0.7.1 on Python 3.14.
- Built on personal time and equipment.
