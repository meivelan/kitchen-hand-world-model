"""Training script for the action-conditioned V-JEPA 2 world model on lerobot/droid_100.

Supports:
1. Single-clip sanity check: `python -m src.train --sanity_check`
2. 10-clip overfit test:     `python -m src.train --max_clips 10 --epochs 50`
3. Full subset training:    `python -m src.train --epochs 20 --batch_size 4`
4. Resume after stop:       `python -m src.train --resume checkpoints/last.pt`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.prepare import DroidActionDataset
from src.model import ActionConditionedVJEPA2, DEFAULT_MODEL_ID, ModelConfig


def run_sanity_check(model: ActionConditionedVJEPA2, device: torch.device) -> None:
    """Pass one synthetic 16-frame clip through encoder and predictor."""
    model.eval()
    dummy_frames = torch.rand(1, 16, 3, 256, 256, device=device)
    dummy_actions = torch.randn(1, 16, model.cfg.action_dim, device=device)
    with torch.no_grad():
        out = model(dummy_frames, dummy_actions)
    print(
        f"[Sanity Check OK] loss={out['loss'].item():.4f}, "
        f"cosine_sim={out['cosine_sim'].item():.4f}, "
        f"pred_shape={tuple(out['pred_latents'].shape)}"
    )


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    global_step: int,
    model: ActionConditionedVJEPA2,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    loss: float,
    best_loss: float,
) -> None:
    """Atomically save a training checkpoint to prevent corruption on unexpected stops."""
    tmp_path = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "loss": loss,
            "best_loss": best_loss,
        },
        tmp_path,
    )
    tmp_path.replace(path)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(
        model_id=args.model_id,
        lora_r=args.lora_r,
        use_lora=not args.no_lora,
        use_action_conditioning=not args.no_actions,
    )
    model = ActionConditionedVJEPA2(cfg).to(device)

    if args.sanity_check:
        run_sanity_check(model, device)
        return

    train_ds = DroidActionDataset(args.data_dir, split="train", max_clips=args.max_clips)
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
    start_epoch = 1
    global_step = 0
    best_loss = float("inf")

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        best_loss = ckpt.get("best_loss", ckpt.get("loss", float("inf")))
        print(
            f"Resumed from {args.resume} "
            f"(epoch={start_epoch - 1}, step={global_step}, best_loss={best_loss:.4f})"
        )

    last_ckpt_path = args.checkpoint_dir / "last.pt"
    best_ckpt_path = args.checkpoint_dir / "best.pt"

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cos = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in pbar:
            frames = batch["frames"].to(device)
            action_cond = batch["action_cond"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(frames, action_cond)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            global_step += 1
            total_loss += loss.item()
            total_cos += out["cosine_sim"].item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", cos=f"{out['cosine_sim'].item():.4f}")

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_checkpoint(
                    last_ckpt_path,
                    epoch=epoch - 1,
                    global_step=global_step,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg,
                    loss=loss.item(),
                    best_loss=best_loss,
                )

        avg_loss = total_loss / max(1, len(train_loader))
        avg_cos = total_cos / max(1, len(train_loader))
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f}, train_cos={avg_cos:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(
                best_ckpt_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                cfg=cfg,
                loss=avg_loss,
                best_loss=best_loss,
            )

        save_checkpoint(
            last_ckpt_path,
            epoch=epoch,
            global_step=global_step,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            loss=avg_loss,
            best_loss=best_loss,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train action-conditioned V-JEPA 2 world model.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--max_clips", type=int, default=None, help="Set e.g. 10 for overfit test.")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--save_every_steps",
        type=int,
        default=100,
        help="Save last.pt every N steps (0 to disable mid-epoch saves).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to checkpoint (e.g. checkpoints/last.pt) to resume from.",
    )
    parser.add_argument("--no_lora", action="store_true")
    parser.add_argument("--no_actions", action="store_true")
    parser.add_argument("--sanity_check", action="store_true", help="Run 1 synthetic clip and exit.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
