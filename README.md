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

![Error by horizon](figures/fig1_occlusion_length.png)

## Verify the results without a GPU

```bash
git clone https://github.com/gimagyeong2-cell/KARMA.git
cd KARMA
python3 scripts/verify_results.py
```

This standard-library check reads all twelve held-out evaluation files and checks the selected epochs against the training histories. Expected mean errors are 25.53 px for DiffMOT and 22.92 px for KARMA. At 16 frames these become 52.42 and 45.30 px. At one frame DiffMOT has the lower error (3.01 vs 3.17 px).

[Full table including untrained anchors](results_final/results.csv) · [Configuration](results_final/cfg.json) · [Training log](logs/final_v2.log) · [Report figures and LaTeX](figures/)

## Run the experiment

The team implementation is [karma_final.py](karma_final.py). It imports D2MP, History_motion_embedding and HMINet from [DiffMOT](https://github.com/Kroery/DiffMOT/tree/eada72e74e54c153b30674d277b97882edc568b8). The team code fits the OU parameters, constructs anchors, trains normalized residuals with a gap-weighted GIoU term and evaluates the four variants. See the [design notes](docs/설계설명서_KARMA.pdf).

Use Linux with a CUDA-enabled PyTorch environment. The requirements list direct dependencies, not a frozen environment. Install Nanum fonts for Korean plots. Obtain the [prepared SportsMOT archive](https://drive.google.com/file/d/1IaBGWzX_ForiXNqPBpUEg8QgTVO2imzX/view?usp=drivesdk) with authorized access. Keep the data private. Place KARMA_colab_data.zip at the repository root. Run from a fresh working directory because the program resumes existing runs and reuses cached validation files.

```bash
python3 -m pip install -r requirements.txt
mkdir run
cp karma_final.py run/
cd run
git clone https://github.com/Kroery/DiffMOT.git
git -C DiffMOT checkout eada72e74e54c153b30674d277b97882edc568b8
unzip ../KARMA_colab_data.zip -d karma_data
python3 karma_final.py --quick
python3 karma_final.py
```

Quick mode checks the pipeline on reduced settings. The full run trains 500 epochs per model with seeds 0, 1 and 2. It writes results under run/results_final. The [trained weights archive](https://drive.google.com/file/d/1bwqKb1kM-eWVjQExVAnWONoomUABjtUn/view?usp=drivesdk) is stored separately. Drive access is independent of GitHub permissions.

## Additional materials

- [Final notebook](notebooks/KARMA_Final.ipynb) assumes a RunPod-style /workspace directory. [Baseline notebook](notebooks/DiffMOT_Baseline.ipynb) uses Colab. Saved outputs and runtime metadata have been stripped.
- [Detection gap analysis](analysis/gap_analysis/) covers the original tracker. Its ID statistics do not measure KARMA.
- To regenerate figures, place the [results ZIP](https://drive.google.com/file/d/1RalO6xSS6weQPpgqHlFHwTF8uR8-x-tu/view?usp=drivesdk) beside [make_figures.py](scripts/make_figures.py) and [examples.json](scripts/examples.json), then run `python3 make_figures.py KARMA_results_final.zip` there.
- [Earlier experiment plan](docs/experiment-plan.md) · [Collaboration workflow](docs/workflow.md) · [Original notes](docs/notes.txt)
