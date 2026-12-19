# KARMA

**Kalman-Anchored Residual Masked Adaptation**  
Occlusion-aware motion prediction for sports multi-object tracking

Given six observed bounding boxes for one player, KARMA predicts the box 1–16 frames ahead. A Kalman filter estimates position and velocity. An Ornstein–Uhlenbeck (OU) model discounts the influence of that velocity over time. A modified DiffMOT network learns a correction to the resulting forecast.

## Evaluation

We simulated missing observations by masking ground-truth tracks from [SportsMOT](https://github.com/MCG-NJU/SportsMOT). The predictor uses box histories without image pixels. The evaluation measures center error in pixels. Lower is better.

| Split | Source | Samples |
| --- | --- | ---: |
| Training | 8 games | 208,387 |
| Checkpoint selection | 3 other games | 46,587 |
| Held-out evaluation | 45 official validation videos | 289,285 |

## Reported results

The final presentation reports the following results across three random seeds.

| Model | Center error (px) ↓ |
| --- | ---: |
| DiffMOT | 25.53 ± 0.66 |
| Last observed position + residual (No Anchor) | 23.50 ± 0.08 |
| Kalman + constant velocity + residual | 22.98 ± 0.11 |
| **KARMA (Kalman + OU + residual)** | **22.92 ± 0.06** |

KARMA reduced mean error by **10.2%** relative to DiffMOT and by **13.6%** at 16 frames. The OU and constant-velocity variants differed by only 0.06 px on average. The full improvement includes changes to training and prediction as well as the anchor. The experiment does not establish improved ID retention in a live tracker.

## Check the reported averages

With repository access and Python 3.8+ installed, run the following commands.

```bash
git clone https://github.com/gimagyeong2-cell/KARMA.git
cd KARMA
python3 scripts/check_summary.py
```

The script compares the rounded means in [sportsmot.csv](benchmarks/sportsmot.csv). It uses only the Python standard library. The CSV contains aggregate results only, so the script cannot verify the 16-frame result or rerun inference.

## Reproduction status

Full training and evaluation instructions are pending integration of the team's experiment files. Before submission, include the following items.

- [ ] Source or cleaned notebooks identifying changes to [upstream DiffMOT](https://github.com/ShuCvlab/DiffMOT), with original notices preserved.
- [ ] Pinned environment, training configuration, seeds and split manifests.
- [ ] Authorized dataset and checkpoint access instructions, plus a held-out example.
- [ ] Tested commands for preprocessing, training and evaluation with expected output.
- [ ] Per-seed and per-horizon metrics to regenerate the report figures.

## Team notes

[Initial experiment plan](docs/experiment-plan.md) · [Collaboration workflow](docs/workflow.md)

The initial plan includes tracking experiments beyond the final motion prediction study. Keep raw videos, embeddings, model weights and credentials out of Git.
