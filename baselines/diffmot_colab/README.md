# DiffMOT tracking baseline on SportsMOT

This archive documents the preliminary Colab tracking experiment. The main KARMA study measures box prediction under simulated observation gaps. These tracking metrics belong to the original DiffMOT baseline alone.

| Split | Videos | Frames | HOTA | DetA | AssA | MOTA | IDF1 | ID switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SportsMOT val, YOLOX-X | 45 | 26,970 | 77.409 | 87.217 | 68.751 | 94.897 | 79.286 | 654 |

[Aggregate CSV](metrics.csv) · [TrackEval summary](pedestrian_summary.txt) · [Per-sequence CSV](pedestrian_detailed.csv)

The detailed CSV contains 45 sequence rows and a COMBINED row. Some metrics such as IDF1 use fractions there and percentages in the summary. Use the combined row for dataset scores.

## Re-evaluation in Colab

1. Follow [DiffMOT_Baseline.ipynb](../../notebooks/DiffMOT_Baseline.ipynb) to prepare [DiffMOT](https://github.com/ShuCvlab/DiffMOT), [SportsMOT](https://github.com/MCG-NJU/SportsMOT), YOLOX-X detections, embeddings and weights. [freeze.txt](freeze.txt) records the baseline environment only (PyTorch 2.0.1+cu118, NumPy 1.26.4).
2. See [sportsmot_colab.yaml](sportsmot_colab.yaml) for inference settings. The unused upstream training path was replaced with null. The notebook patches diffmot.py to skip training data during evaluation, use info_dir and filter frame filenames. In tracker/DiffMOTtracker.py and tracker/matching.py, replace obsolete dtype=np.float with dtype=float where present (one and six occurrences in the archived versions). Preserve explicit types such as np.float32.
3. Generate tracking files with the notebook. For scoring, each sequence needs gt/gt.txt and seqinfo.ini under /content/KARMA_data/datasets/val/val/<sequence>/ and a matching <sequence>.txt under /content/KARMA_data/results/sportsmot_yolox_x/. TrackEval is imported from /content/DiffMOT/external/TrackEval.
4. From this directory in the prepared Colab environment run:

```bash
MPLBACKEND=Agg /content/diffmot_env/bin/python evaluate_sportsmot.py
```

The script checks the sequence and frame counts and writes to /content/KARMA_data/evaluation/sportsmot_yolox_x/. Raw annotations, checkpoints and per-frame predictions are not bundled.
