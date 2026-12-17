# SurpriseCurate

**A world model that picks its own training data.**

SurpriseCurate uses a self-supervised video world model's *surprise*, meaning how badly it predicts what happens next, to clean and choose robot video data. A smaller, curated dataset should then train an action-conditioned predictor that **plans better on a real robot arm** than one trained on random data of the same size.

> Headline result to aim for: *"Trained on 40% of the data, chosen by surprise, the planner matches or beats the full dataset on real-robot planning success."*

## How it works

```
robot episodes (LeRobot, SO-ARM101)
        │
        ▼
1. features.py   frozen V-JEPA 2 encoder → one latent z_t per step (cached to disk once)
        │
        ▼
2. train.py      action-conditioned predictor  z_{t+1} ≈ f(z_t, a_t)   (PyTorch, DDP-ready)
        │
        ▼
3. surprise.py   held-out prediction error per episode = "surprise"
                 + optional Physlint flags → keep / drop / downsample
        │
        ▼
4. train.py      retrain on each subset: random | rules-only | surprise | full
        │
        ▼
5. planner.py    CEM planning in latent space toward a goal image
6. evaluate.py   rollout error vs horizon, planning success, data-kept vs success chart
```

**Curation rule (start here, then tune):**

| Surprise | Physlint flag | Action |
|---|---|---|
| Very high (top ~5%) | any failure | Drop: likely broken data |
| Very low (bottom ~30%) | – | Keep only a sample: boring or duplicate |
| Middle to high | pass | Keep: the most informative clips |

Surprise is scored **out-of-fold** (K-fold over episodes), so an episode is never scored by a model that trained on it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# tests: synthetic data, no downloads (set SURPRISECURATE_NETWORK=1 to also run the real model + dataset test)
python -m pytest tests -q

# 1) cache V-JEPA 2 latents once (resumable; ~40 min on an M1 Pro for 100 episodes)
scripts/cache_latents.sh
#   = python -m surprisecurate.features --repo-id RoboColosseum/so101-stack-cubes \
#       --revision 14dfe1059c1c3be29244612d0f1eb0a03aa78a98 --camera-key observation.images.front --clip-len 8 --stride 6 --batch 8 --out cache/
#     python scripts/check_cache.py --cache cache/

# 2) the whole v1 experiment: split -> rule flags -> out-of-fold surprise -> subsets -> sweep -> report + charts
scripts/run_v1.sh cache results          # resumable; ~9 min on an M1 Pro (MPS)
scripts/run_v1.sh --synthetic /tmp/synth results_synth/   # same pipeline on a synthetic cache

# 2-process DDP on CPU (macOS needs the loopback address)
torchrun --nproc_per_node=2 --master_addr=127.0.0.1 -m surprisecurate.train --cache cache/ --subset full --out ckpt/full.pt
```

The steps can also be run one at a time (`surprisecurate.surprise`, `.train`, `.evaluate`); external Physlint-style flags go in with `--flags flags.json` (`--external-flags` on the experiment CLI). A fixed, seeded 20% test split (`results/split.json`) is never scored, selected from or trained on. Scoring, subset building, training and evaluation all assert it; the rule thresholds are fit on the pool only.

## v1 results (offline, measured)

**Setup.**
- **Data:** `RoboColosseum/so101-stack-cubes` (revision `14dfe10`), 100 episodes, a single two-stage cube-stacking task, front camera.
- **Encoder:** V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), frozen. Each latent step embeds an 8-frame clip at 256 px, sampled at 5 steps/s. That gives 51–108 steps per episode, 1024-D.
- **Predictor:** 3-layer MLP, residual, trained on 4-step rollouts for at most 1,500 steps. Early stopping uses a 10% holdout from inside each subset, so a model fits on 90% of its subset (for example 14 of 16 episodes at 20%). Runs stopped between 350 and 1,250 steps.
- **Split:** 80 pool episodes and 20 test episodes.
- **Surprise:** 5-fold out-of-fold over the pool.
- **Comparison:** each method picks the same number of episodes from the pool. Results are averaged over 3 seeds and measured as test L1 between the rollout and the true latents.

**Result: on this dataset, surprise curation did not measurably beat random selection.**

Test rollout L1 at horizon 8 (mean ± sample std over 3 training seeds; lower is better):

| Pool kept | Episodes | Random | Rules-only | Surprise + rules |
|---|---|---|---|---|
| 20% | 16 | 0.2260 ± 0.0016 | 0.2260 ± 0.0045 | 0.2228 ± 0.0021 |
| 40% | 32 | 0.2008 ± 0.0061 | 0.1997 ± 0.0044 | 0.1993 ± 0.0052 |
| 60% | 48 | 0.1916 ± 0.0057 | 0.1856 ± 0.0016 | 0.1848 ± 0.0032 |
| 80% | 64 | 0.1798 ± 0.0022 | 0.1781 ± 0.0006 | 0.1799 ± 0.0024 |
| 100% | 80 | 0.1710 ± 0.0027 | | |

What the table supports:
- **The predictor learns real dynamics.** Copying the last latent forward scores 0.181 / 0.365 / 0.404 at horizons 1 / 8 / 16. The full-pool predictor scores 0.131 / 0.171 / 0.193.
- **More data keeps helping.** No subset method gets close to the full pool, so this dataset shows no "40% matches full" effect.
- **The rules found nothing to drop.** They flagged 0 of 100 episodes, so "rules-only" here is just random sampling with a different seed. Its gap from random (up to 0.006 at 60%) gives a sense of the noise.
- **Surprise is nominally ahead at 20–60%, but the experiment can't separate it from noise.**
  - Surprise − random is −0.0033, −0.0015, −0.0067 and +0.0002 at 20/40/60/80%, about the same size as the random-vs-rules gap.
  - The largest gap is at 60%: there, the three paired seeds differ by −0.0088, −0.0024 and −0.0090 (t = −3.1, p ≈ 0.09 with 2 degrees of freedom).
- **How to read the ±:**
  - It is training-seed spread only, not uncertainty over the 20 test episodes.
  - The surprise subset is the same across seeds at 20–60% (it is a deterministic ranking), so its ± leaves out the subset-draw noise that random's ± includes.
- **There is little for surprise to find in this data.** Out-of-fold surprise is narrow (0.124–0.154, median 0.135). The episodes it ranks highest look like ordinary successful demos (`results/gallery_dropped.png`).
- **The surprise-only ablation picked exactly the same subsets as surprise + rules**, because no flags were raised. Its runs are reused rather than retrained, so its line on the chart is not independent evidence.

`cache/` and `results/` are git-ignored, so regenerate them with the two commands in Quick start. Runs on one MPS machine were bit-for-bit repeatable; other hardware is untested. Charts: `results/data_kept_vs_rollout_error.png`, `results/rollout_error_vs_horizon.png`, `results/gallery_dropped.png`, `results/gallery_kept_top.png`. All numbers: `results/report.json`.

**Not measured yet (targets):** planning success on a real or simulated SO-101. The question of whether surprise helps on messier data, with real failures or own recordings that keep bad episodes, is still open; the next step is to plant or record bad episodes and rerun.

## What to measure

1. **Rollout error vs. horizon:** how many steps ahead the predictor stays accurate.
2. **Planning success rate** on the real SO-ARM101: about 20 trials per task, 2–3 simple tasks (reach, push, place).
3. **Data-efficiency curve:** fraction of data kept (x) vs. success (y), one line per selection method. This is the main chart.
4. **Gallery of dropped clips:** what surprise threw out, for the write-up and demo.

## Six-week plan

| Week | Goal |
|---|---|
| 1 | Read I-JEPA, V-JEPA, V-JEPA 2 (incl. action-conditioned). Get the encoder running and cache latents. |
| 2 | Record SO-ARM101 episodes (keep some bad ones on purpose). Add the surprise score as a Physlint check. |
| 3 | Train predictors and run the four subsets. |
| 4 | CEM planner on the real arm, 2–3 tasks. |
| 5 | Evals and charts, plus one 2-GPU DDP run with throughput numbers. |
| 6 | Clean repo, short paper-style write-up, X thread with demo video. |

**Backup plan:** if real-arm planning is flaky, run planning in a simulated SO-ARM101 (MuJoCo) and keep the real-arm curation results.

## Notes

- The encoder stays frozen, and latents are cached once, so everything after step 1 runs cheaply on one GPU.
- `features.py` loads V-JEPA 2 via Hugging Face `transformers` and LeRobot through a thin adapter. Both libraries change their APIs between versions, so check the adapter against the versions you install.
- Built on personal time and equipment.
