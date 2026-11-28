"""Compare two YOLO experiment results.csv files.

Run inside cmpe401-yolo-project after baseline_640 and experiment_800 finish:
    python compare_yolo_runs.py

Requires: pandas, matplotlib
"""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Compare YOLO experiments")
    parser.add_argument(
        "--baseline", default="runs/cmpe401/baseline_640/results.csv",
        help="Path to the baseline CSV file",
    )
    parser.add_argument(
        "--experiment", default="runs/cmpe401/experiment_800/results.csv",
        help="Path to the experiment CSV file",
    )
    parser.add_argument("--output", default="figures", help="Output folder")
    args = parser.parse_args()

    baseline = pd.read_csv(args.baseline)
    experiment = pd.read_csv(args.experiment)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
        ("metrics/mAP50(B)", "mAP@50"),
        ("metrics/mAP50-95(B)", "mAP@50-95"),
    ]
    labels = [label for _, label in metrics]
    b_values = [baseline.iloc[-1][column] for column, _ in metrics]
    e_values = [experiment.iloc[-1][column] for column, _ in metrics]

    # Chart 1: final validation scores
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    bars_b = ax.bar(x - 0.18, b_values, 0.36, label="Baseline (640)")
    bars_e = ax.bar(x + 0.18, e_values, 0.36, label="Experiment (800)")
    ax.bar_label(bars_b, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars_e, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.57)
    ax.set_ylabel("Validation score")
    ax.set_title("YOLO11n: Baseline vs Higher Resolution (Epoch 40)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "comparison_metrics.png", dpi=180)
    plt.close(fig)

    # Chart 2: how both mAP metrics change over 40 epochs
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(baseline["epoch"], baseline["metrics/mAP50(B)"], label="640 mAP@50")
    ax.plot(experiment["epoch"], experiment["metrics/mAP50(B)"], label="800 mAP@50")
    ax.plot(baseline["epoch"], baseline["metrics/mAP50-95(B)"], label="640 mAP@50-95")
    ax.plot(experiment["epoch"], experiment["metrics/mAP50-95(B)"], label="800 mAP@50-95")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_title("YOLO11n Validation mAP During Training")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "comparison_map_curves.png", dpi=180)
    plt.close(fig)


    # Chart 3: Training vs validation loss comparison
    loss_types = [
        ("train/box_loss", "val/box_loss", "Box Loss"),
        ("train/cls_loss", "val/cls_loss", "Classification Loss"),
        ("train/dfl_loss", "val/dfl_loss", "DFL Loss"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    for ax, (train_col, val_col, title) in zip(axes, loss_types):
        ax.plot(
            baseline["epoch"], baseline[train_col],
            label="640 Train", linestyle="-"
        )
        ax.plot(
            baseline["epoch"], baseline[val_col],
            label="640 Validation", linestyle="--"
        )
        ax.plot(
            experiment["epoch"], experiment[train_col],
            label="800 Train", linestyle="-"
        )
        ax.plot(
            experiment["epoch"], experiment[val_col],
            label="800 Validation", linestyle="--"
        )

        ax.set_title(title)
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.2)
        ax.legend()

    axes[-1].set_xlabel("Epoch")
    fig.suptitle("YOLO11n Training vs Validation Loss", fontsize=14)
    fig.tight_layout()
    fig.savefig(output / "comparison_loss_curves.png", dpi=180)
    plt.close(fig)

    print("Final epoch metrics:")
    for (column, label), baseline_value, experiment_value in zip(metrics, b_values, e_values):
        improvement = (experiment_value / baseline_value - 1) * 100
        print(f"{label:12}: {baseline_value:.4f} -> {experiment_value:.4f} ({improvement:+.2f}%)")
    print(f"Saved figures to: {output.resolve()}")


if __name__ == "__main__":
    main()
