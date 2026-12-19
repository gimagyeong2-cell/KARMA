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

## Method and repository guide

The network predicts a normalized correction to the Kalman–OU forecast. The correction is rescaled at each gap using training-set displacement statistics. Each example uses six observations and a target 1–16 frames ahead. The Kalman state also accumulates earlier observations in the continuous track.

| Path | Purpose |
|---|---|
| [karma_final.py](karma_final.py) | Team implementation of anchors, masked examples, gap conditioning, residual training and weighted GIoU |
| [evaluate.py](evaluate.py) | Standalone scoring of CPU anchors or a trained GPU checkpoint |
| [results_final](results_final/) | Configuration, per-seed histories, held-out metrics and summary CSV |
| [notebooks](notebooks/) | Original experiment workflows with outputs stripped |
| [DiffMOT tracking baseline](baselines/diffmot_colab/) | Colab setup, TrackEval script and scores for 45 videos (HOTA 77.409, IDF1 79.286). These scores apply only to the original tracker. |
| [analysis](analysis/) | Earlier detector gap study on the original tracker |
| [scripts](scripts/) | Verification, plotting and exploratory code |
| [figures](figures/) | PNG, PDF and LaTeX report assets |

## Environment

The original RunPod notebook records Python 3.12.3 and an NVIDIA RTX A5000 (24,564 MiB). The exact training package and CUDA versions were not recorded. [requirements.txt](requirements.txt) lists dependencies. The separate [CPU requirements](requirements-cpu.txt) record the NumPy and Matplotlib versions used to check the evaluation and plotting tools.

From the repository root, run the following in a fresh Python environment. No credentials or dataset are needed for these checks.

```bash
python3 -m pip install -r requirements-cpu.txt
python3 -m unittest discover -s tests
python3 -m zipfile -c /tmp/karma-plots.zip results_final
MPLBACKEND=Agg python3 scripts/make_figures.py /tmp/karma-plots.zip
```

The synthetic test checks three untrained predictors on a stationary player. Plotting writes four figures and a LaTeX file beside the script. Font substitution may affect layout.

## Held-out data

Use the official [SportsMOT](https://github.com/MCG-NJU/SportsMOT) annotations under their terms or obtain the prepared archive from the team through the course submission. Data and model files are distributed separately. For evaluation alone, place the official validation annotations under `karma_data/gt/val/<sequence>/gt/gt.txt`. Training also needs the corresponding train directory.

From the repository root, if using the course archive, run `unzip KARMA_colab_data.zip -d karma_data`. One held-out file is `karma_data/gt/val/v_00HRwkvvjtQ_c001/gt/gt.txt`. The program masks future observations in continuous tracks and scores only valid targets. It averages the 16 horizon means equally.

### CPU baseline without weights

```bash
python3 evaluate.py --anchor-only --model ou --sequence v_00HRwkvvjtQ_c001
python3 evaluate.py --anchor-only --model ou
```

Expected mean center errors are 23.948 px for the example and 28.803 px across 289,285 validation samples. These are uncorrected Kalman–OU predictions.

### Evaluate trained models without retraining

Use a separate Linux environment with CUDA-enabled PyTorch. Install the dependencies and the exact upstream revision used in the experiment. Unpack the trusted course checkpoint archive under checkpoints, preserving the results_final directory.

```bash
python3 -m pip install -r requirements.txt
git clone https://github.com/Kroery/DiffMOT.git DiffMOT
git -C DiffMOT checkout eada72e74e54c153b30674d277b97882edc568b8
unzip KARMA_results_final_models.zip 'results_final/*/best.pt' -d checkpoints
python3 evaluate.py --model ou --seed 0 --checkpoint checkpoints/results_final/seed0/ou/best.pt --sequence v_00HRwkvvjtQ_c001
python3 evaluate.py --model ou --seed 0 --checkpoint checkpoints/results_final/seed0/ou/best.pt
```

Choose matching model and checkpoint directories (ou, cv, none, diffmot) and seed (0, 1, 2). Repeat for all three seeds to compare with the table. Use --batch-size 512 if memory is limited. Checkpoint inference requires CUDA and was not rerun during repository preparation.

## Training

After GPU setup, use a fresh working directory to avoid cached scores in the published results. Install Nanum fonts for Korean plots.

```bash
mkdir run
cp karma_final.py run/
cd run
ln -s ../DiffMOT DiffMOT
ln -s ../karma_data karma_data
python3 karma_final.py --quick
python3 karma_final.py
```

Quick mode checks the pipeline. Full training uses 500 epochs, batch size 2048, learning rate 0.0001, loss weight 1.43164086 and gap weight coefficient 2. Outputs go to run/results_final.

## Qualitative examples

![Held-out trajectory forecasts](figures/fig4_qualitative.png)

Compare each trajectory endpoint with the target star. The middle panel shows an example where DiffMOT is closer. The last panel illustrates a large error across methods.

## Team and acknowledgements

김하경 · 손지훈 · 이주환 — Sungkyunkwan University, Intelligent Vision.

We use [DiffMOT](https://github.com/Kroery/DiffMOT/tree/eada72e74e54c153b30674d277b97882edc568b8) for D2MP, History_motion_embedding and HMINet, [ByteTrack](https://github.com/ifzhang/ByteTrack) for the Kalman formulation and [SportsMOT](https://github.com/MCG-NJU/SportsMOT) for the trajectories. ChatGPT assisted with debugging, repository organization, evaluation utilities and documentation.
