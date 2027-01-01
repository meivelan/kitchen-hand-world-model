"""Inference & 1-step action-scoring script for the action-conditioned V-JEPA 2 world model.

Examples:
    # Score true vs. zero vs. random actions on a held-out test clip:
    python -m src.infer --checkpoint checkpoints/best.pt --data_dir data/processed --clip_idx 0

    # Run inference on an arbitrary MP4 video (zero action conditioning by default):
    python -m src.infer --checkpoint checkpoints/best.pt --video_path path/to/video.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.prepare import ACTION_COND_DIM, DroidActionDataset, sample_clip_frames
from src.model import ActionConditionedVJEPA2, ModelConfig


@torch.no_grad()
def score_actions(
    model: ActionConditionedVJEPA2,
    frames: torch.Tensor,
    true_action: torch.Tensor | None,
    num_random: int = 5,
) -> list[dict[str, float | str]]:
    """Compare predicted future latent error across true, zero, and random actions."""
    results: list[dict[str, float | str]] = []

    if true_action is not None:
        out = model(frames, true_action)
        results.append(
            {
                "action_type": "true_action",
                "mse": out["loss"].item(),
                "cosine_sim": out["cosine_sim"].item(),
            }
        )

    zero_action = torch.zeros(1, frames.shape[1], model.cfg.action_dim, device=frames.device)
    out_zero = model(frames, zero_action)
    results.append(
        {
            "action_type": "zero_action",
            "mse": out_zero["loss"].item(),
            "cosine_sim": out_zero["cosine_sim"].item(),
        }
    )

    for i in range(num_random):
        rand_action = torch.randn_like(zero_action)
        out_rand = model(frames, rand_action)
        results.append(
            {
                "action_type": f"random_action_{i}",
                "mse": out_rand["loss"].item(),
                "cosine_sim": out_rand["cosine_sim"].item(),
            }
        )

    return results


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg: ModelConfig = ckpt["config"]

    model = ActionConditionedVJEPA2(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    if args.video_path is not None:
        arr = sample_clip_frames(
            args.video_path,
            start_frame=args.start_frame,
            num_frames=16,
            stride=1,
            image_size=256,
        )
        frames = torch.from_numpy(arr).float().unsqueeze(0).to(device) / 255.0
        true_action = None
        clip_label = args.video_path.stem
    else:
        ds = DroidActionDataset(args.data_dir, split=args.split)
        sample = ds[args.clip_idx]
        frames = sample["frames"].unsqueeze(0).to(device)
        true_action = sample["action_cond"].unsqueeze(0).to(device)
        clip_label = sample["clip_id"]

    scores = score_actions(model, frames, true_action, num_random=args.num_random)

    print(f"\n=== Inference Results ({clip_label}) ===")
    print(f"{'Action':<20} | {'MSE ↓':>10} | {'Cosine ↑':>10}")
    print("-" * 46)
    for row in scores:
        print(f"{row['action_type']:<20} | {row['mse']:>10.4f} | {row['cosine_sim']:>10.4f}")

    out_path = args.output_json or (args.checkpoint.parent / f"infer_{clip_label}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "clip": clip_label,
                "checkpoint": str(args.checkpoint),
                "scores": scores,
            },
            f,
            indent=2,
        )
    print(f"Saved inference artifact to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference / action scoring on a clip or MP4.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--clip_idx", type=int, default=0)
    parser.add_argument("--video_path", type=Path, default=None, help="Optional raw MP4 path.")
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--num_random", type=int, default=5)
    parser.add_argument("--output_json", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
