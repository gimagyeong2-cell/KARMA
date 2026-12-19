"""Check arithmetic from the reported SportsMOT means, without model inference."""
import csv
from pathlib import Path


def main():
    summary = Path(__file__).resolve().parents[1] / "benchmarks" / "sportsmot.csv"
    with summary.open(encoding="utf-8", newline="") as stream:
        errors = {row["model"]: float(row["mean_px"]) for row in csv.DictReader(stream)}
    for baseline in ("DiffMOT", "No Anchor", "Kalman-CV"):
        delta = errors[baseline] - errors["KARMA"]
        print(f"KARMA vs {baseline}: {delta:.2f} px lower ({100 * delta / errors[baseline]:.2f}%)")


if __name__ == "__main__":
    main()
