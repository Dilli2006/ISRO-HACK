from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from ml_pipeline.data import ColorizationPatchDataset, find_patch_dirs
from ml_pipeline.models import build_colorizer, require_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight TIR colorization U-Net.")
    parser.add_argument("--patch-root", default="output/patches")
    parser.add_argument("--model-out", default="models/colorizer_unet.pth")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--augment", action="store_true", default=True, help="Enable data augmentation")
    parser.add_argument("--no-augment", action="store_false", dest="augment", help="Disable data augmentation")
    parser.add_argument("--patience", type=int, default=80, help="Early stopping patience (0=disabled)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch, nn = require_torch()
    from torch.utils.data import DataLoader

    patch_dirs = find_patch_dirs(args.patch_root)
    if not patch_dirs:
        raise SystemExit(f"No complete patch samples found under {args.patch_root}")
    print(f"Found {len(patch_dirs)} training patches")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)} cuda={torch.version.cuda}")
    else:
        print("CUDA unavailable; training will run on CPU.")

    dataset = ColorizationPatchDataset(args.patch_root, augment=args.augment).dataset
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    model = build_colorizer(args.base_channels).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"model_params={param_count:,}")

    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    patience_counter = 0

    losses: list[float] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        progress = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for tir, rgb in progress:
            tir = tir.to(device, non_blocking=True)
            rgb = rgb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pred = model(tir)
                loss = criterion(pred, rgb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        epoch_loss = running / max(len(loader), 1)
        losses.append(epoch_loss)
        lr_now = scheduler.get_last_lr()[0]
        print(f"epoch={epoch} loss={epoch_loss:.6f} lr={lr_now:.2e}")

        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_channels": args.base_channels,
                    "epochs": epoch,
                    "losses": losses,
                    "best_loss": best_loss,
                    "augmentation": args.augment,
                    "normalization": "per-sample percentile 2-98 to [0, 1]",
                },
                out,
            )
        else:
            patience_counter += 1

        # Early stopping
        if args.patience > 0 and patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break

    print(f"best_loss={best_loss:.6f} saved={out}")


if __name__ == "__main__":
    main()
