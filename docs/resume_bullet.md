# Resume bullets (measured numbers only)

- Built a robot-video curation pipeline (frozen V-JEPA 2 latents, action-conditioned latent world model, 5-fold out-of-fold "surprise" scores) and ran a seed-paired study with 0-40% planted corruption: curation cut corrupted training episodes from 13.6 to 6.6 of 32, while the rollout-error gap to random stayed within noise (95% CI -0.016 to +0.010).
- Showed that surprise detects action/video mismatch that rule checks miss (AUROC 0.91 at 10% corruption, 3 episodes, falling to 0.59 at 40%; 0 rule recall), and on a real 50-episode SO-101 teleop dataset it ranked the 3 worst capture-defect episodes, found by an independent pixel scan, first to third of 40.
