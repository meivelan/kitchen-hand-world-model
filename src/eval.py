"""Evaluate the action-conditioned world model against key baselines:

1. `no_change`: Persistence baseline (predict future latents == context latents).
2. `untuned`: Pretrained V-JEPA 2 predictor without LoRA or action conditioning.
3. `shuffled_actions`: Tuned model with batch-shuffled robot action conditioning.
4. `tuned`: Full tuned model with aligned robot action conditioning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.prepare import DroidActionDataset
from src.model import ActionConditionedVJEPA2, DEFAULT_MODEL_ID, ModelConfig


@torch.no_grad()
def evaluate_mode(
    model: ActionConditionedVJEPA2,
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
        action_cond = batch["action_cond"].to(device)

        if mode == "shuffled_actions" and action_cond.shape[0] > 1:
            perm = torch.randperm(action_cond.shape[0], device=device)
            action_cond = action_cond[perm]

        out = model(frames, action_cond=None if mode == "untuned" else action_cond)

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
    test_ds = DroidActionDataset(args.data_dir, split=args.split)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    untuned_cfg = ModelConfig(
        model_id=args.model_id,
        use_lora=False,
        use_action_conditioning=False,
    )
    untuned_model = ActionConditionedVJEPA2(untuned_cfg).to(device)
    no_change_mse, no_change_cos = evaluate_mode(untuned_model, test_loader, device, "no_change")
    untuned_mse, untuned_cos = evaluate_mode(untuned_model, test_loader, device, "untuned")

    results = [
        ("No-change baseline", no_change_mse, no_change_cos),
        ("Untuned V-JEPA 2", untuned_mse, untuned_cos),
    ]

    if args.checkpoint is not None and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        tuned_cfg: ModelConfig = ckpt["config"]
        tuned_model = ActionConditionedVJEPA2(tuned_cfg).to(device)
        tuned_model.load_state_dict(ckpt["model_state_dict"])

        shuf_mse, shuf_cos = evaluate_mode(tuned_model, test_loader, device, "shuffled_actions")
        tuned_mse, tuned_cos = evaluate_mode(tuned_model, test_loader, device, "tuned")
        results.append(("Tuned + Shuffled Actions", shuf_mse, shuf_cos))
        results.append(("Tuned + True Actions", tuned_mse, tuned_cos))
    else:
        print(f"Checkpoint not found at {args.checkpoint}; skipping tuned evaluations.")

    print("\n=== Evaluation Summary ===")
    print(f"{'Method':<26} | {'MSE ↓':>10} | {'Cosine ↑':>10}")
    print("-" * 52)
    for name, mse, cos in results:
        print(f"{name:<26} | {mse:>10.4f} | {cos:>10.4f}")

    out_path = args.output_json or (args.checkpoint.parent / f"eval_{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": args.split,
                "checkpoint": str(args.checkpoint),
                "results": [
                    {"method": name, "mse": mse, "cosine_sim": cos} for name, mse, cos in results
                ],
            },
            f,
            indent=2,
        )
    print(f"Saved evaluation artifact to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate action-conditioned world model baselines.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
