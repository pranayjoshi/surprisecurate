# Curating robot video by world-model surprise: it finds some bad episodes, and test error does not move

Pranay Joshi, December 2026. Code and data pointers: [repo link]

I scored robot episodes by how badly a small action-conditioned world model predicts them, and used that score to choose training subsets. On 80 SO-101 cube-stacking episodes with up to 40% of the pool deliberately corrupted, surprise-based curation kept about half as many corrupted episodes as a random subset of the same size (6.6 against 13.6 of 32, mean over 5 seeds). It did not lower held-out rollout error: the seed-paired gap to random at 40% corruption was -0.0030, 95% interval [-0.0155, +0.0096]. Training on all 80 episodes, with 32 of them corrupted, beat every 40% subset. Surprise and simple rules detected different defects: surprise caught action/video mismatch (AUROC 0.91 at 10% corruption with 3 such episodes, falling to 0.79 and 0.59 at 20% and 40%), which no rule saw, and missed frozen cameras, which the rules caught every time. On a real teleoperation dataset, the three episodes surprise ranked highest were the three an independent pixel scan had ranked worst. Everything is offline and small (pools of 80 and 40 episodes, no robot), so read it as a measured negative result that contains one useful detector.

## 1. Method

A frozen V-JEPA 2 ViT-L encoder (`facebook/vjepa2-vitl-fpc64-256`) embeds each 8-frame clip into a 1024-D latent, at 5 latent steps per second. Latents are cached once.

The world model is an action-conditioned residual MLP, z<sub>t+1</sub> = z<sub>t</sub> + f(z<sub>t</sub>, a<sub>t</sub>), with three hidden layers of 1,024 units. It trains on 4-step rollouts for at most 1,500 steps, with early stopping on a 10% holdout taken from inside the training subset.

The pool is split into 5 folds. Each episode's surprise is its mean one-step latent L1 error under the model trained on the other four folds, so no episode is scored by a model that saw it.

The selection rule was fixed before the corruption runs: drop the top 5% of surprise; drop rule-flagged episodes; sample the rest without replacement (Efraimidis-Spirakis) with weight equal to the squared rank-percentile, with the bottom 30% ("boring") down-weighted by 0.25. The intent was to drop broken data at the top, thin out redundant data at the bottom, and favour the informative middle-high band.

The baselines are `random`; `rules` (drop flagged episodes, sample the rest at random); `surprise_only` (the rule without flags); `surprise_topk` (an earlier deterministic top-k version); `full` (the whole pool). The rules are cheap per-episode checks on actions and latent step sizes: non-finite values, length, static arm, action spike, frozen span and latent jump, with thresholds fit on the pool.

Each method selects the same number of pool episodes (20/40/60/80% of the pool), a new model trains on them with 5 seeds, and I measure rollout L1 on held-out test episodes. The headline metric is horizon 8 (1.6 s). The test split is fixed, seeded, and never scored, selected from or trained on.

## 2. Data

For planted corruption I used `RoboColosseum/so101-stack-cubes`, 100 episodes, split once into 80 pool and 20 test. I corrupted 0, 10, 20 or 40% of the pool (nested levels, balanced types, test untouched):

- *frozen camera*: 30-60% of the frames replaced by one frame, then re-encoded through V-JEPA 2;
- *mismatched actions*: real video, actions from another pool episode;
- *swapped clip*: from a cut at 30-70% of the episode, latents from another episode.

For real defects I used `wenyixu101/so101-pick-and-place`, 50 real teleoperation episodes (40 pool / 10 test). I chose it from my own Physlint audits as the only real SO-arm dataset there with a content-level flag. Its top camera repeats frames and lags the arm by about 0.2-0.3 s in every episode, and a few episodes are worse.

## 3. Results

### 3.1 Curation versus random under corruption

| Pool corrupted | random | rules | surprise | top-k | full pool |
|---|---|---|---|---|---|
| 0% | 0.2010 ± 0.0045 | 0.2015 ± 0.0033 | 0.1989 ± 0.0018 | 0.1979 ± 0.0013 | 0.1716 ± 0.0023 |
| 10% | 0.2070 ± 0.0061 | 0.2073 ± 0.0036 | 0.2075 ± 0.0021 | 0.2087 ± 0.0049 | 0.1789 ± 0.0040 |
| 20% | 0.2099 ± 0.0048 | 0.2118 ± 0.0049 | 0.2100 ± 0.0033 | 0.2101 ± 0.0024 | 0.1882 ± 0.0026 |
| 40% | 0.2210 ± 0.0089 | 0.2221 ± 0.0071 | 0.2181 ± 0.0026 | 0.2145 ± 0.0015 | 0.2024 ± 0.0043 |

*Table 1. Test rollout L1 at horizon 8 with 40% of the pool kept (32 episodes), mean ± sd over 5 seeds, 20 test episodes.*

![Figure 1](../figures/dose_response.png)

*Figure 1. The same numbers as Table 1, plus the surprise-only ablation.*

At 40% corruption, the corrupted episodes in the 32-episode training set average 13.6 for random, 8.2 for rules, 6.6 for surprise and 6.0 for top-k. Curation removes about half of them. Every seed-paired gap to random has a 95% t-interval that includes zero, at every level (at 40%: surprise -0.0030 [-0.0155, +0.0096], top-k -0.0066 [-0.0186, +0.0055]). The full pool, with 32 corrupted episodes, is better than every subset at every level: 48 clean plus 32 corrupted episodes beat 32 carefully chosen ones.

Test error from surprise subsets does vary less across seeds at 40% corruption (sd 0.0026 against 0.0089 for random). Part of that comes from the surprise subsets themselves varying less between seeds (mean pairwise Jaccard 0.56 against 0.25).

### 3.2 What each detector sees

| Pool corrupted | Surprise AUROC (frozen / mismatched / swapped / all) | Rule recall (frozen / mismatched / swapped) | Rule precision |
|---|---|---|---|
| 10% | 0.33 / 0.91 / 0.22 / 0.52 | 1.0 / 0 / 0 | 0.75 |
| 20% | 0.20 / 0.79 / 0.54 / 0.53 | 1.0 / 0 / 0.2 | 0.86 |
| 40% | 0.00 / 0.59 / 0.34 / 0.31 | 1.0 / 0 / 0.3 | 0.93 |

*Table 2. Detection of planted episodes. AUROC 0.5 is chance; below 0.5 means the corrupted episodes look less surprising than clean ones.*

![Figure 2](../figures/detection.png)

*Figure 2. AUROC of out-of-fold surprise by corruption type.*

The two detectors are complementary. Mismatched actions are invisible to rules, because the video and the actions are each a plausible demo; only a model of how actions move the scene can see that they do not belong together. Frozen frames are trivial for rules and look *unsurprising* to the model, since a frozen stretch is easy to predict. At 40% corruption all 11 frozen episodes fall in the boring bottom 30%, so the down-weighting of boring episodes removes them, and the top-5% drop does almost nothing. The rules' one false positive is the same clean episode at every level.

Surprise gets worse at ranking corruption as corruption grows (overall AUROC 0.52, 0.53, 0.31). The likely cause is that the out-of-fold scoring models are trained on more corrupted data at higher levels, so corruption starts to look normal to them.

### 3.3 Real defects

Before looking at any surprise score, I scanned the raw top-camera video of every episode for frames where the arm was commanded to move but the image did not change. The worst five were episodes 15, 3, 47, 6 and 24. Out-of-fold surprise ranked episodes 3, 47 and 15 first to third out of the 40 pool episodes. Episode 6 was in the test split and never scored. Episode 24, whose video lag drifts within the episode, ranked 12th. Across the pool, surprise and the pixel scan have a Spearman correlation of 0.40 (Figure 3).

![Figure 3](../figures/real_teleop_surprise_vs_pixel_scan.png)

*Figure 3. Out-of-fold surprise against the pixel scan, 40 pool episodes. Squares are Physlint top-camera freeze warnings.*

Physlint's per-episode warnings on this dataset are a weak label: most mark idle starts plus the camera lag every episode has, and they sit near the bottom of the surprise ranking (median rank 34 of 40). As on the planted data, finding the bad episodes did not lower test error. At 40% kept, horizon-8 rollout L1 is 0.2673 ± 0.0047 for random and 0.2621 ± 0.0061 for surprise, against 0.2367 for the full pool. Of 32 seed-paired gaps (4 methods, 4 keep fractions, 2 test sets), 5 intervals exclude zero, in both directions, and none for the sampled surprise rule.

### 3.4 Offline planning

To check whether the models are useful for control, a CEM planner gets a held-out start latent and the latent H steps later, and plans H joint targets. I compare the plan's final target with the action the robot actually recorded, on 100 pairs per horizon from the 20 clean test episodes. At H = 4 (0.8 s) the 80-episode model's final target is 14.3 ± 0.2 units off (mean over 6 joints; degrees for the arm), against 17.2 for holding the current action. Models trained on 16 episodes do worse than holding, whichever method picked them, and at 32 or more episodes the methods are indistinguishable from each other. At H = 8 the mean pool action beats the full model (17.9 against 18.8), and on the real dataset holding beats every model at H = 4. When asked to rank the true motion among all test motions, the model improves steadily with data (mean rank 0.32 at 16 episodes, 0.135 at 80; chance about 0.5), so it learns action effects that CEM only partly uses.

![Figure 4](../figures/planning_clean.png)

*Figure 4. Planning error against recorded actions on clean data, with hold and mean-action baselines.*

## 4. What worked and what didn't

Out-of-fold surprise is a usable detector for one class of defect that rules cannot see, action/video mismatch (3, 6 and 11 episodes at the three levels, and its AUROC falls from 0.91 to 0.59 as corruption rises), and on real data it ranked the worst capture defects at the top. Rules and surprise together removed somewhat more corruption than either alone (6.6 corrupted episodes kept at 40%, against 7.2 for surprise alone and 8.2 for rules; the per-seed counts overlap, so the gap to surprise alone is small).

None of that reached the metric I cared about. No curation method beat random on held-out rollout error, on planted or real data. The original curation idea, drop the most surprising tail and keep the middle-high band, assumed bad data is surprising. Two of the three planted defects make data *more* predictable. At this scale the cost of discarding 60% of the data is larger than the cost of training on corrupted data, so a curation rule has to remove a lot of harm before it can win.

## 5. Limitations

- Pools of 80 and 40 episodes, test sets of 20 and 10, 5 seeds. The ± values cover training seeds only. Effects smaller than about 0.01 in rollout L1 cannot be resolved.
- The `latent_jump` threshold (1.25 times the pool's 99th-percentile step) was chosen after I looked at its swap recall on latent-space stand-ins of the planted types, which flatters the rules' swap recall.
- The real dataset's defects are labelled by my own pixel scan and lag measurements, done once. Physlint's survey count ("5 of 10 datasets failed") was mostly frozen-frame findings that Physlint later rated likely false positive or "review".
- Mismatched and swapped episodes are made in latent and action space; only the frozen-camera episodes go through real video.
- One embodiment (SO-101), one camera and one task per dataset. Planning is offline against recorded actions; no plan ran on a robot or in simulation.

## 6. Reproduce

The README's Reproduce section has the full command sequence: cache latents (`scripts/cache_latents.sh`), build the planted caches (`scripts/make_planted.sh`), run `surprisecurate.experiment --save-ckpts` and `surprisecurate.plan_eval` per level on the shared split, then `surprisecurate.dose_response`, the real-data cache (`scripts/cache_real_so101_teleop.sh`) and its experiment with `--external-flags`, and finally `scripts/make_writeup_figures.py`. Each step is resumable and runs on one laptop GPU. Every number in this note is in `figures/dose_response.json`, `figures/writeup_numbers.json`, or a `results_*/report.json` / `plan_report.json`.
