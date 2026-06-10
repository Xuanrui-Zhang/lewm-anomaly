# Anomaly-detection run summary

- Frozen checkpoint: `anomaly/checkpoints/lewm_cube_epoch_20_object.ckpt`
- Nominal: 500 calibration + 500 test; perturbed: 3×3×3 cells × 100.
- Conformal target α = 0.05; local window = 1 steps.

## Headline (local detector, AUROC, mean over seeds)
- Best cell: **physical-med = 0.86** (latent, local).
- Physical (low/med/high): 0.82 / 0.86 / 0.78.
- Global-max latent AUROC averages ~0.52 → the VoE
  surprise is transient; only the local window recovers it.

## Empirical calibration (Type-I rate, target 0.05)
- latent_local: 0.042
- pixel_local: 0.046
- latent_global: 0.052
- pixel_global: 0.060

## Figures
- `figures/auroc_bar_chart.{pdf,png}` — headline local latent vs pixel.
- `figures/global_vs_local.{pdf,png}` — locality finding.
- `figures/calibration_diagram.{pdf,png}` — empirical α vs target.
- `figures/score_distributions.png` — score histograms.
