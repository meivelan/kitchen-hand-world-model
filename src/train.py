"""Training script for the action-conditioned V-JEPA 2 world model on lerobot/droid_100.

Supports:
1. Single-clip sanity check: `python -m src.train --sanity_check`
2. 10-clip overfit test:     `python -m src.train --max_clips 10 --epochs 50`
3. Full subset training:    `python -m src.train --epochs 20 --batch_size 4`
4. Resume after stop:       `python -m src.train --resume checkpoints/last.pt`
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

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


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON artifacts so unexpected stops never corrupt history."""
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(path)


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
    history: dict[str, list[dict[str, Any]]],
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
            "history": history,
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
    history_path = args.checkpoint_dir / "history.json"
    config_path = args.checkpoint_dir / "train_config.json"

    start_epoch = 1
    global_step = 0
    best_loss = float("inf")
    history: dict[str, list[dict[str, Any]]] = {"epochs": [], "steps": []}

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        best_loss = ckpt.get("best_loss", ckpt.get("loss", float("inf")))

        # Preserve prior training history without deleting already-completed epochs/steps
        loaded_history = ckpt.get("history")
        if loaded_history is None and history_path.exists():
            with history_path.open("r", encoding="utf-8") as f:
                loaded_history = json.load(f)
        if isinstance(loaded_history, dict):
            history["epochs"] = [
                e for e in loaded_history.get("epochs", []) if e.get("epoch", 0) < start_epoch
            ]
            history["steps"] = [
                s for s in loaded_history.get("steps", []) if s.get("global_step", 0) <= global_step
            ]

        print(
            f"Resumed from {args.resume} "
            f"(epoch={start_epoch - 1}, step={global_step}, best_loss={best_loss:.4f}, "
            f"preserved_epochs={len(history['epochs'])})"
        )
    else:
        save_json_atomic(config_path, asdict(cfg))

    last_ckpt_path = args.checkpoint_dir / "last.pt"
    best_ckpt_path = args.checkpoint_dir / "best.pt"

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_t0 = time.time()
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
            step_loss = loss.item()
            step_cos = out["cosine_sim"].item()
            total_loss += step_loss
            total_cos += step_cos
            pbar.set_postfix(loss=f"{step_loss:.4f}", cos=f"{step_cos:.4f}")

            history["steps"].append(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "loss": step_loss,
                    "cosine_sim": step_cos,
                }
            )

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_checkpoint(
                    last_ckpt_path,
                    epoch=epoch - 1,
                    global_step=global_step,
                    model=model,
                    optimizer=optimizer,
                    cfg=cfg,
                    loss=step_loss,
                    best_loss=best_loss,
                    history=history,
                )
                save_json_atomic(history_path, history)

        avg_loss = total_loss / max(1, len(train_loader))
        avg_cos = total_cos / max(1, len(train_loader))
        elapsed = time.time() - epoch_t0
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f}, train_cos={avg_cos:.4f} ({elapsed:.1f}s)")

        history["epochs"].append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": avg_loss,
                "train_cos": avg_cos,
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_sec": round(elapsed, 2),
            }
        )
        save_json_atomic(history_path, history)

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
                history=history,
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
            history=history,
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
