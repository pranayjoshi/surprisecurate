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
v1 runs end to end (2026-12-17).
- **Environment:** venv on Python 3.14 with torch 2.15, transformers 5.27.1 and lerobot[dataset] 0.7.1, on MPS.
- **Data:** `cache/` holds 100 episodes of RoboColosseum/so101-stack-cubes.
- **Experiment:** `scripts/run_v1.sh cache results`.
- **Result:** surprise was not separable from random on this dataset; the rules flagged nothing. See the README "v1 results" section.
- **Next:** messier data (planted or recorded bad episodes); a sampled rather than top-k "middle-high" surprise rule.
