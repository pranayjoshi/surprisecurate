# SurpriseCurate — notes for Claude Code

## Goal
Use a frozen V-JEPA 2 encoder plus a small action-conditioned latent predictor. Each episode's out-of-fold prediction error ("surprise") is used to curate robot video data. Test whether a surprise-curated subset beats random and rules-only subsets of the same size.

## 2-day v1 scope (offline only)
- Data: one public SO-101 LeRobot dataset from Hugging Face (no own recordings yet).
- Day 1: `pytest tests` passes; fix the V-JEPA 2 and LeRobot adapters in `surprisecurate/features.py` for the installed versions; cache latents to `cache/`; run `surprise.py` and sanity-check the top and bottom clips.
- Day 2: train on the random, rules, surprise and full subsets; run `evaluate.py`; make the chart (data kept vs. rollout error) and a gallery of dropped clips; write the README results section.
- Out of scope for v1: real-arm CEM planning, own data collection, multi-GPU.

## Rules
- PyTorch only. Keep the encoder frozen and cache latents once.
- Score surprise out-of-fold only: never score an episode with a model trained on it.
- Report only measured numbers. Mark anything unmeasured as a target.
- Personal project: own laptop and accounts only; nothing from WorldEngine.

## Status
All experiments finished (2026-12-17); write-up drafted in README.md, docs/writeup.md (+ PDF), docs/x_thread.md and docs/resume_bullet.md. Nothing committed, pushed or posted yet.
- Environment: venv on Python 3.14 with torch 2.15, transformers 5.27.1 and lerobot[dataset] 0.7.1, on MPS.
- Data: `cache/` (stack-cubes, 100 eps), `cache_planted/p00..p40` (planted corruption, nested), `cache_real/so101_teleop/` (wenyixu101/so101-pick-and-place, 50 eps).
- Results: `results_p00..p40` and `results_real_teleop` (5 seeds, sampled surprise rule, checkpoints + plan_report.json); `figures/` holds the dose-response charts and the write-up figures (`scripts/make_writeup_figures.py`). `results/` (v1, 3 seeds, top-k rule) is superseded by `results_p00`.
- Result: curation removes about half the planted corruption but no method beats random on test rollout error at any level; the full pool beats every 40% subset. Surprise catches mismatched actions, rules catch frozen cameras. On real data surprise's top 3 match an independent pixel scan's worst 3. Offline CEM beats holding the current action at H=4 only with 32 or more training episodes, loses to the mean action at H=8, and loses to holding on the real data.
- Open: real-arm or simulated planning; larger pools. The Physlint flags and pixel scan the real-data run needs are committed in `data/`.
