# Curating robot video by world-model surprise: it finds some bad episodes, and test error does not move

Pranay Joshi, December 2026. Code, data pointers and full tables: [github.com/pranayjoshi/surprisecurate](https://github.com/pranayjoshi/surprisecurate)

I scored robot episodes by how badly a small action-conditioned world model predicts them, and used that score to choose training subsets. On 80 SO-101 cube-stacking episodes with up to 40% of the pool deliberately corrupted, surprise-based curation kept about half as many corrupted episodes as a random subset of the same size (6.6 against 13.6 of 32, mean over 5 seeds). It did not lower held-out rollout error: the seed-paired gap to random at 40% corruption was -0.0030, 95% interval [-0.0155, +0.0096]. Training on all 80 episodes, with 32 of them corrupted, beat every 40% subset. Surprise and simple rules detected different defects: surprise caught action/video mismatch (AUROC 0.91 at 10% corruption with 3 such episodes, falling to 0.79 and 0.59 at 20% and 40%), which no rule saw, and missed frozen cameras, which the rules caught every time. On a real teleoperation dataset, the three episodes surprise ranked highest were the three an independent pixel scan had ranked worst. Everything is small and offline, so read it as a measured negative result that contains one useful detector.

## 1. Method and data

A frozen V-JEPA 2 ViT-L encoder embeds each 8-frame clip into a 1024-D latent, at 5 latent steps per second. An action-conditioned residual MLP, z<sub>t+1</sub> = z<sub>t</sub> + f(z<sub>t</sub>, a<sub>t</sub>), trains on 4-step rollouts. Each episode's surprise is its mean one-step latent L1 error under a model trained on the other four of five folds, so no episode is scored by a model that saw it.

The selection rule, fixed before the corruption runs, drops the top 5% of surprise and any rule-flagged episodes, then samples the rest with weight equal to the squared rank-percentile, down-weighting the bottom 30% ("boring") by 0.25. The rules are cheap checks on actions and latent step sizes (non-finite values, length, static arm, action spike, frozen span, latent jump). Baselines are random, rules alone, surprise without rules, a deterministic top-k version and the full pool. Each method keeps the same number of episodes, a new model trains on them with 5 seeds, and I measure rollout L1 at horizon 8 (1.6 s) on a fixed test split that is never scored, selected from or trained on.

For planted corruption I split `RoboColosseum/so101-stack-cubes` into 80 pool and 20 test episodes and corrupted 0, 10, 20 or 40% of the pool three ways: *frozen camera* (30-60% of frames replaced by one frame, re-encoded), *mismatched actions* (from another pool episode) and *swapped clip* (latents from another episode after a cut). The real-defect set is `wenyixu101/so101-pick-and-place`, 50 teleoperation episodes (40 pool / 10 test), whose top camera repeats frames and lags the arm by about 0.2-0.3 s in every episode.

## 2. Results

### 2.1 Curation removes corrupted episodes, test error stays put

![Figure 1](../figures/dose_response.png)

*Figure 1. Test rollout L1 at horizon 8, 40% of the pool kept (32 episodes), 5 seeds. Tables in the [README](../README.md#results).*

At 40% corruption, the 32-episode training sets contain on average 13.6 corrupted episodes for random, 8.2 for rules, 6.6 for surprise and 6.0 for top-k. Every seed-paired gap to random has a 95% t-interval that includes zero, at every corruption level. The full pool is better than every subset at every level: 48 clean plus 32 corrupted episodes beat 32 carefully chosen ones.

### 2.2 Surprise and rules see different defects

![Figure 2](../figures/detection.png)

*Figure 2. AUROC of out-of-fold surprise by corruption type. 0.5 is chance.*

Rules cannot see mismatched actions, because the video and the actions are each a plausible demo. Frozen frames are trivial for rules (recall 1.0 at every level) and look *unsurprising* to the model, since a frozen stretch is easy to predict. At 40% corruption all 11 frozen episodes fall in the boring bottom 30%, so the down-weighting removes them and the top-5% drop does almost nothing. Overall surprise AUROC drops as corruption grows (0.52, 0.53, 0.31), likely because the scoring models train on more corrupted data and it starts to look normal to them.

### 2.3 Real defects

Before looking at any surprise score, I scanned the top-camera video for frames where the arm was commanded to move but the image did not change. The worst five were episodes 15, 3, 47, 6 and 24. Out-of-fold surprise ranked 3, 47 and 15 first to third of the 40 pool episodes. Episode 6 was in the test split; episode 24, whose lag drifts within the episode, ranked 12th. Across the pool the Spearman correlation is 0.40.

![Figure 3](../figures/real_teleop_surprise_vs_pixel_scan.png)

*Figure 3. Out-of-fold surprise against the pixel scan, 40 pool episodes. Squares are Physlint top-camera freeze warnings.*

As on the planted data, finding the bad episodes did not lower test error. At 40% kept, horizon-8 rollout L1 is 0.2673 ± 0.0047 for random and 0.2621 ± 0.0061 for surprise, against 0.2367 for the full pool. Of 32 seed-paired gaps, 5 intervals exclude zero, in both directions, and none for the sampled surprise rule.

### 2.4 Offline planning

A CEM planner gets a held-out start latent and the latent H steps later; I compare its final joint target with the recorded action (100 pairs per horizon, clean test episodes). At H = 4 (0.8 s) the 80-episode model is 14.3 ± 0.2 units off against 17.2 for holding the current action. Models trained on 16 episodes do worse than holding; from 32 episodes up the models beat holding and the selection methods are indistinguishable. At H = 8 the mean pool action beats the full model (17.9 against 18.8). On the real dataset holding beats every model at H = 4.

## 3. What worked and what didn't

Detection worked. Surprise flags action/video mismatch, which rules miss, though less reliably as corruption rises, and on real data it put the worst capture defects at the top. Rules and surprise together kept 6.6 corrupted episodes at 40%, against 7.2 for surprise alone and 8.2 for rules; the per-seed counts overlap, so the gap to surprise alone is small.

None of that reached held-out rollout error, on planted or real data. The curation rule assumed bad data is surprising, and two of the three planted defects make data *more* predictable. At this scale discarding 60% of the data costs more than training on corrupted data, so a curation rule has to remove a lot of harm before it can win.

## 4. Limitations

- Pools of 80 and 40 episodes, test sets of 20 and 10, 5 seeds. The ± values cover training seeds only; effects below about 0.01 rollout L1 cannot be resolved.
- The `latent_jump` threshold (1.25 times the pool's 99th-percentile step) was chosen after I looked at its swap recall on latent-space stand-ins of the planted types, which flatters the rules.
- The real dataset's defects are labelled by my own pixel scan and lag measurements, done once. Physlint's per-episode warnings there are a weak label: most mark idle starts plus the lag every episode has.
- Mismatched and swapped episodes are made in latent and action space; only frozen-camera episodes go through real video.
- One embodiment (SO-101), one camera and one task per dataset. Planning is offline against recorded actions; no plan ran on a robot or in simulation.

Reproduction steps and full result tables are in the README's [Reproduce](../README.md#reproduce) and [Results](../README.md#results) sections.
