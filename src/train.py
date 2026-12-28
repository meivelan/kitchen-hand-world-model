"""Training script for the hand-conditioned kitchen world model.

Supports the three-stage workflow:
1. Single-clip sanity check: `python -m src.train --sanity_check`
2. 10-clip overfit test:     `python -m src.train --max_clips 10 --epochs 50`
3. Full subset training:    `python -m src.train --epochs 20 --batch_size 4`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.prepare import KitchenHandDataset
from src.model import DEFAULT_MODEL_ID, HandConditionedVJEPA2, ModelConfig


def run_sanity_check(model: HandConditionedVJEPA2, device: torch.device) -> None:
    """Pass one synthetic 16-frame clip through encoder and predictor."""
    model.eval()
    dummy_frames = torch.rand(1, 16, 3, 256, 256, device=device)
    dummy_hands = torch.randn(1, 16, model.cfg.hand_motion_dim, device=device)
    with torch.no_grad():
        out = model(dummy_frames, dummy_hands)
    print(
        f"[Sanity Check OK] loss={out['loss'].item():.4f}, "
        f"cosine_sim={out['cosine_sim'].item():.4f}, "
        f"pred_shape={tuple(out['pred_latents'].shape)}"
    )


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(
        model_id=args.model_id,
        lora_r=args.lora_r,
        use_lora=not args.no_lora,
        use_hand_conditioning=not args.no_hands,
    )
    model = HandConditionedVJEPA2(cfg).to(device)

    if args.sanity_check:
        run_sanity_check(model, device)
        return

    train_ds = KitchenHandDataset(args.data_dir, split="train", max_clips=args.max_clips)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cos = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            frames = batch["frames"].to(device)
            hand_motion = batch["hand_motion"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(frames, hand_motion)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cos += out["cosine_sim"].item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", cos=f"{out['cosine_sim'].item():.4f}")

        avg_loss = total_loss / max(1, len(train_loader))
        avg_cos = total_cos / max(1, len(train_loader))
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f}, train_cos={avg_cos:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt_path = args.checkpoint_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "loss": best_loss,
                },
                ckpt_path,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train hand-conditioned V-JEPA 2 world model.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--max_clips", type=int, default=None, help="Set e.g. 10 for overfit test.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--no_lora", action="store_true")
    parser.add_argument("--no_hands", action="store_true")
    parser.add_argument("--sanity_check", action="store_true", help="Run 1 synthetic clip and exit.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
