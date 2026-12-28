"""Evaluate the hand-conditioned world model against key baselines:

1. `no_change`: Persistence baseline (predict future latents == context latents).
2. `untuned`: Pretrained V-JEPA 2 predictor without LoRA or hand conditioning.
3. `shuffled_hands`: Tuned model with batch-shuffled hand-motion conditioning.
4. `tuned`: Full tuned model with aligned hand-motion conditioning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.prepare import KitchenHandDataset
from src.model import DEFAULT_MODEL_ID, HandConditionedVJEPA2, ModelConfig


@torch.no_grad()
def evaluate_mode(
    model: HandConditionedVJEPA2,
    loader: DataLoader,
    device: torch.device,
    mode: str,
) -> tuple[float, float]:
    """Return (mean_mse, mean_cosine_sim) for a given evaluation mode."""
    model.eval()
    total_mse = 0.0
    total_cos = 0.0
    steps = 0

    for batch in tqdm(loader, desc=f"Eval [{mode}]"):
        frames = batch["frames"].to(device)
        hand_motion = batch["hand_motion"].to(device)

        if mode == "shuffled_hands" and hand_motion.shape[0] > 1:
            perm = torch.randperm(hand_motion.shape[0], device=device)
            hand_motion = hand_motion[perm]

        out = model(frames, hand_motion=None if mode == "untuned" else hand_motion)

        if mode == "no_change":
            ctx = out["ctx_latents"]
            tgt = out["tgt_latents"]
            n = min(ctx.shape[1], tgt.shape[1])
            mse = F.mse_loss(ctx[:, :n], tgt[:, :n]).item()
            cos = F.cosine_similarity(ctx[:, :n], tgt[:, :n], dim=-1).mean().item()
        else:
            mse = out["loss"].item()
            cos = out["cosine_sim"].item()

        total_mse += mse
        total_cos += cos
        steps += 1

    return total_mse / max(1, steps), total_cos / max(1, steps)


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = KitchenHandDataset(args.data_dir, split=args.split)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # 1. Untuned + no-change baselines
    untuned_cfg = ModelConfig(
        model_id=args.model_id,
        use_lora=False,
        use_hand_conditioning=False,
    )
    untuned_model = HandConditionedVJEPA2(untuned_cfg).to(device)
    no_change_mse, no_change_cos = evaluate_mode(untuned_model, test_loader, device, "no_change")
    untuned_mse, untuned_cos = evaluate_mode(untuned_model, test_loader, device, "untuned")

    results = [
        ("No-change baseline", no_change_mse, no_change_cos),
        ("Untuned V-JEPA 2", untuned_mse, untuned_cos),
    ]

    # 2. Tuned + shuffled hands if checkpoint exists
    if args.checkpoint is not None and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        tuned_cfg: ModelConfig = ckpt["config"]
        tuned_model = HandConditionedVJEPA2(tuned_cfg).to(device)
        tuned_model.load_state_dict(ckpt["model_state_dict"])

        shuf_mse, shuf_cos = evaluate_mode(tuned_model, test_loader, device, "shuffled_hands")
        tuned_mse, tuned_cos = evaluate_mode(tuned_model, test_loader, device, "tuned")
        results.append(("Tuned + Shuffled Hands", shuf_mse, shuf_cos))
        results.append(("Tuned + Hand Motion", tuned_mse, tuned_cos))
    else:
        print(f"Checkpoint not found at {args.checkpoint}; skipping tuned evaluations.")

    print("\n=== Evaluation Summary ===")
    print(f"{'Method':<26} | {'MSE ↓':>10} | {'Cosine ↑':>10}")
    print("-" * 52)
    for name, mse, cos in results:
        print(f"{name:<26} | {mse:>10.4f} | {cos:>10.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate kitchen hand world model baselines.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
