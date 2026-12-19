"""Recompute published center errors from 12 saved evaluation files (CPU)."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parents[1] / "results_final"
means = {}
for model in ("diffmot", "none", "cv", "ou"):
    scores = []
    for seed in range(3):
        folder = root / f"seed{seed}" / model
        val = json.loads((folder / "val.json").read_text(encoding="utf-8"))
        with (folder / "history.csv").open(encoding="utf-8") as stream:
            epochs = list(csv.DictReader(stream))
        if len(epochs) != 50 or val["epoch"] not in [int(e["epoch"]) for e in epochs]:
            raise ValueError(f"Check training history in {folder}")
        px = val["score"][0]
        if len(px) != 16:
            raise ValueError(f"Expected 16 horizons in {folder}")
        scores.append(px)
    averages = [mean(row) for row in scores]
    means[model] = mean(averages)
    print(f"{model:8s} {means[model]:.2f} +/- {stdev(averages):.2f} px, "
          f"g=16: {mean(row[-1] for row in scores):.2f} px")
print(f"Mean reduction: {100*(1-means['ou']/means['diffmot']):.1f}%")
