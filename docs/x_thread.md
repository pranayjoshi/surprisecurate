# X thread draft (not posted)

Replace `[repo link]` before posting. Character counts are for the post text only.

**1/7** (attach `figures/dose_response.png`)

I tried curating robot video by world-model "surprise": score each episode by how badly a small V-JEPA 2 latent world model predicts it, then train on the chosen subset.

It finds some bad episodes. Test error doesn't move. A thread on a mostly negative result.

**2/7** (no image)

Setup: 80 SO-101 cube-stacking episodes, with 0-40% of them deliberately corrupted (frozen camera, actions from another demo, spliced clips). Keep 40%, retrain, and compare held-out rollout error with random subsets of the same size, over 5 seeds.

**3/7** (attach `figures/dose_response_gap.png`)

At 40% corruption, surprise curation kept 6.6 corrupted episodes in its 32, against 13.6 for random.

The rollout error gap to random: -0.003, 95% CI [-0.016, +0.010].

Training on all 80 episodes, 32 of them corrupted, beat every subset.

**4/7** (attach `figures/detection.png`)

Surprise and simple rules catch different defects.

Real video with another demo's actions: surprise AUROC 0.91 at 10% corruption (3 episodes), 0.59 at 40%. Rule recall 0.

Frozen camera: rules catch all of them, and surprise ranks them below clean episodes, since a frozen frame is easy to predict.

**5/7** (attach `figures/real_teleop_surprise_vs_pixel_scan.png`)

Real data: 50 teleop episodes with a laggy, frame-repeating camera. I scanned the pixels before looking at any score.

Surprise's top 3 of 40 pool episodes were the pixel scan's worst 3. Curating on the scores still didn't lower rollout error.

**6/7** (attach `figures/planning_clean.png`)

Offline planning check: CEM on the full model lands 14.3 joint units from the recorded target at 0.8 s, against 17.2 for holding the current action. Models trained on 16 episodes lose to holding, and at 1.6 s a fixed mean action beats the model. Offline only.

**7/7** (no image)

What I take from it: at 80 episodes, quantity beats cleanliness, and "drop the most surprising clips" is the wrong rule for defects that make data more predictable.

Code, every number and the caveats: [repo link]
