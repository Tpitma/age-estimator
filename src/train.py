"""Fine-tune a pretrained CNN to predict age from a face crop.

Example:
    python src/train.py --data data/UTKFace --epochs 15
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import AgeDataset, eval_transform, list_utkface, split_items, train_transform
from model import ARCHS, AgeRegressor, get_device, predict_with_flip, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/UTKFace", help="folder containing UTKFace images")
    p.add_argument("--arch", default="resnet18", choices=ARCHS)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--limit", type=int, default=0, help="use only N images (quick debugging)")
    p.add_argument("--no-pretrained", action="store_true", help="train from scratch")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    abs_err, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device).float()
        pred = predict_with_flip(model, x).clamp(1, 100)
        abs_err += (pred - y).abs().sum().item()
        n += len(y)
    return abs_err / n


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    items = list_utkface(args.data)
    if args.limit:
        items = items[:args.limit]
    train_items, val_items, test_items = split_items(items, seed=args.seed)
    print(f"Images: {len(train_items)} train / {len(val_items)} val / {len(test_items)} test")

    ages = [a for _, a in train_items]
    age_mean, age_std = statistics.mean(ages), statistics.pstdev(ages) or 1.0

    pin = device.type == "cuda"
    train_loader = DataLoader(AgeDataset(train_items, train_transform(args.img_size)),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(AgeDataset(val_items, eval_transform(args.img_size)),
                            batch_size=args.batch_size, num_workers=args.workers, pin_memory=pin)

    model = AgeRegressor(args.arch, pretrained=not args.no_pretrained,
                         age_mean=age_mean, age_std=age_std).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    # L1 loss on the normalised target == directly minimising mean absolute error.
    criterion = nn.L1Loss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_mae, history = float("inf"), []

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running, seen = time.time(), 0.0, 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for x, y in bar:
            x, y = x.to(device), y.to(device).float()
            target = (y - model.age_mean) / model.age_std
            with torch.autocast(device_type="cuda", enabled=use_amp):
                z = model.backbone(x).squeeze(1)
                loss = criterion(z, target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item() * len(y)
            seen += len(y)
            bar.set_postfix(train_mae=f"{running / seen * age_std:.2f}y")

        train_mae = running / max(seen, 1) * age_std
        val_mae = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        flag = ""
        if val_mae < best_mae:
            best_mae = val_mae
            save_checkpoint(out / "best.pt", model, args.img_size, extra={
                "val_mae": val_mae, "epoch": epoch, "seed": args.seed,
                "data": args.data, "limit": args.limit,
            })
            flag = "  <- best, saved"
        print(f"Epoch {epoch:2d} | train MAE {train_mae:5.2f} | val MAE {val_mae:5.2f} "
              f"| {time.time() - start:5.0f}s{flag}")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"\nDone. Best validation MAE: {best_mae:.2f} years -> {out / 'best.pt'}")
    print("Next: python src/evaluate.py   (scores the held-out test set)")


if __name__ == "__main__":
    main()
