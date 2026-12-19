"""Score the trained model on the held-out test split and make result plots.

Example:
    python src/evaluate.py --checkpoint checkpoints/best.pt
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import AgeDataset, eval_transform, list_utkface, split_items
from model import get_device, load_checkpoint, predict_with_flip

BUCKETS = [(1, 12), (13, 19), (20, 29), (30, 39), (40, 49), (50, 59), (60, 69), (70, 100)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--data", default=None, help="defaults to the folder used for training")
    p.add_argument("--out", default="results")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    items = list_utkface(args.data or ckpt["data"])
    if ckpt.get("limit"):
        items = items[:ckpt["limit"]]
    # Same seed as training -> exactly the same images the model never saw.
    _, _, test_items = split_items(items, seed=ckpt["seed"])

    loader = DataLoader(AgeDataset(test_items, eval_transform(ckpt["img_size"])),
                        batch_size=args.batch_size, num_workers=args.workers)
    preds, truths = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(predict_with_flip(model, x.to(device)).clamp(1, 100).cpu())
            truths.append(y)
    pred = torch.cat(preds).numpy()
    true = torch.cat(truths).numpy()
    err = np.abs(pred - true)

    summary = {
        "test_images": int(len(true)),
        "mae_years": round(float(err.mean()), 2),
        "median_abs_error": round(float(np.median(err)), 2),
        "within_5_years_pct": round(float((err <= 5).mean() * 100), 1),
        "within_10_years_pct": round(float((err <= 10).mean() * 100), 1),
        "mae_by_age_group": {},
    }
    labels, bucket_mae = [], []
    for lo, hi in BUCKETS:
        mask = (true >= lo) & (true <= hi)
        if mask.any():
            label = f"{lo}-{hi}" if hi < 100 else f"{lo}+"
            labels.append(label)
            bucket_mae.append(float(err[mask].mean()))
            summary["mae_by_age_group"][label] = {"mae": round(bucket_mae[-1], 2),
                                                  "n": int(mask.sum())}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    # Predicted vs. true age
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(true, pred, s=6, alpha=0.3, color="#2a6fdb", edgecolors="none")
    ax.plot([0, 100], [0, 100], color="#444", linewidth=1, linestyle="--", label="perfect")
    ax.set(xlabel="True age", ylabel="Predicted age", xlim=(0, 100), ylim=(0, 100),
           title=f"Test set: MAE {summary['mae_years']} years")
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "pred_vs_true.png", dpi=150)

    # Error by age group
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, bucket_mae, color="#2a6fdb")
    for i, v in enumerate(bucket_mae):
        ax.text(i, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set(xlabel="True age group", ylabel="Mean absolute error (years)",
           title="Where the model struggles")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "mae_by_age_group.png", dpi=150)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved metrics and plots to {out}/")


if __name__ == "__main__":
    main()
