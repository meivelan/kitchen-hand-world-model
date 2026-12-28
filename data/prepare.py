"""Prepare 16-frame EPIC-KITCHENS-100 clips and hand-motion tensors.

Expected inputs (downloaded separately by the user):
- Videos under `--video_dir` (e.g. `data/raw/P01_01.MP4` or `P01/videos/P01_01.MP4`)
- EPIC-KITCHENS-100 action CSVs & hand-object bounding-box annotations under `--annotations_dir`

Outputs under `--output_dir`:
- `clips/<clip_id>.pt` containing `frames` (T, C, H, W) uint8 and `hand_motion` (T, D) float32
- `manifest.json` with train/val/test split metadata (split by whole `video_id`)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


HAND_STATE_DIM = 10  # [lx, ly, lw, lh, l_present, rx, ry, rw, rh, r_present]
HAND_MOTION_DIM = 20  # [state_t (10), delta_t (10)]


@dataclass
class ClipRecord:
    clip_id: str
    video_id: str
    split: str
    start_frame: int
    end_frame: int
    path: str
    narration: str = ""


def find_video_path(video_dir: Path, video_id: str) -> Path | None:
    """Locate a video file by `video_id` under `video_dir`."""
    for ext in (".MP4", ".mp4", ".mkv", ".avi"):
        candidates = list(video_dir.rglob(f"{video_id}{ext}"))
        if candidates:
            return candidates[0]
    return None


def sample_clip_frames(
    video_path: Path,
    start_frame: int,
    num_frames: int = 16,
    stride: int = 2,
    image_size: int = 256,
) -> np.ndarray:
    """Read `num_frames` RGB frames from `video_path` at `stride` and resize to `image_size`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames: list[np.ndarray] = []
    try:
        for i in range(num_frames):
            frame_idx = start_frame + i * stride
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
            frames.append(resized)
    finally:
        cap.release()

    if len(frames) < num_frames:
        raise ValueError(
            f"Clip starting at {start_frame} in {video_path.name} yielded {len(frames)}/{num_frames} frames."
        )

    # (T, H, W, C) -> (T, C, H, W)
    arr = np.stack(frames, axis=0).transpose(0, 3, 1, 2)
    return arr


def extract_hand_motion(
    hand_boxes: pd.DataFrame | None,
    frame_indices: list[int],
) -> np.ndarray:
    """Build a (T, HAND_MOTION_DIM) float32 tensor from per-frame hand boxes.

    Expected `hand_boxes` columns (normalized to [0, 1] or pixel coords—adapt to your
    EPIC-KITCHENS-100 annotation format):
        frame, side ('left'/'right'), cx, cy, w, h

    Note: EPIC-KITCHENS-100 uses a head-mounted camera, so 2D hand motion in image
    coordinates mixes hand articulation with head ego-motion.
    """
    t_steps = len(frame_indices)
    states = np.zeros((t_steps, HAND_STATE_DIM), dtype=np.float32)

    if hand_boxes is not None and not hand_boxes.empty:
        grouped = hand_boxes.groupby("frame")
        for t, f_idx in enumerate(frame_indices):
            if f_idx not in grouped.groups:
                continue
            rows = grouped.get_group(f_idx)
            for _, row in rows.iterrows():
                side = str(row.get("side", "")).lower()
                vec = np.array(
                    [row["cx"], row["cy"], row["w"], row["h"], 1.0],
                    dtype=np.float32,
                )
                if side.startswith("l"):
                    states[t, 0:5] = vec
                elif side.startswith("r"):
                    states[t, 5:10] = vec

    deltas = np.zeros_like(states)
    deltas[1:] = states[1:] - states[:-1]
    return np.concatenate([states, deltas], axis=-1)


def split_videos(
    video_ids: list[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Assign whole videos to train/val/test so no video leaks across splits."""
    rng = np.random.default_rng(seed)
    unique_ids = sorted(set(video_ids))
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_ratio))) if n >= 2 else 0

    mapping: dict[str, str] = {}
    for i, vid in enumerate(unique_ids):
        if i < n_test:
            mapping[vid] = "test"
        elif i < n_test + n_val:
            mapping[vid] = "val"
        else:
            mapping[vid] = "train"
    return mapping


def load_hand_boxes_for_video(annotations_dir: Path, video_id: str) -> pd.DataFrame | None:
    """Load precomputed EPIC-KITCHENS-100 hand bounding boxes for `video_id` if present.

    Adapt this loader to match the exact CSV/PKL schema you download from
    `epic-kitchens/EPIC-Kitchens-100-Annotations`.
    """
    candidate = annotations_dir / "hand_objects" / f"{video_id}.csv"
    if candidate.exists():
        return pd.read_csv(candidate)
    return None


def prepare_dataset(
    video_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    num_frames: int = 16,
    stride: int = 2,
    image_size: int = 256,
    max_clips_per_video: int = 20,
    seed: int = 42,
) -> list[ClipRecord]:
    """Cut clips from available videos and save tensors + manifest."""
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    action_csv = annotations_dir / "EPIC_100_train.csv"
    if not action_csv.exists():
        raise FileNotFoundError(
            f"Missing {action_csv}. Download EPIC-Kitchens-100-Annotations into {annotations_dir}."
        )

    df = pd.read_csv(action_csv)
    available_videos = [
        vid for vid in df["video_id"].unique() if find_video_path(video_dir, vid) is not None
    ]
    if not available_videos:
        raise FileNotFoundError(f"No matching EPIC-KITCHENS videos found under {video_dir}.")

    video_splits = split_videos(available_videos, seed=seed)
    records: list[ClipRecord] = []

    for vid in tqdm(available_videos, desc="Preparing videos"):
        video_path = find_video_path(video_dir, vid)
        assert video_path is not None
        hand_boxes = load_hand_boxes_for_video(annotations_dir, vid)

        vid_rows = df[df["video_id"] == vid].head(max_clips_per_video)
        for idx, row in vid_rows.iterrows():
            start_frame = int(row.get("start_frame", 0))
            end_frame = start_frame + (num_frames - 1) * stride
            frame_indices = [start_frame + i * stride for i in range(num_frames)]

            try:
                frames = sample_clip_frames(
                    video_path,
                    start_frame=start_frame,
                    num_frames=num_frames,
                    stride=stride,
                    image_size=image_size,
                )
            except ValueError:
                continue

            hand_motion = extract_hand_motion(hand_boxes, frame_indices)
            clip_id = f"{vid}_{start_frame}_{idx}"
            clip_path = clips_dir / f"{clip_id}.pt"
            torch.save(
                {
                    "frames": torch.from_numpy(frames),
                    "hand_motion": torch.from_numpy(hand_motion),
                },
                clip_path,
            )
            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    video_id=vid,
                    split=video_splits[vid],
                    start_frame=start_frame,
                    end_frame=end_frame,
                    path=str(clip_path.relative_to(output_dir)),
                    narration=str(row.get("narration", "")),
                )
            )

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    print(f"Saved {len(records)} clips across {len(available_videos)} videos to {output_dir}")
    return records


class KitchenHandDataset(Dataset):
    """PyTorch Dataset returning 16-frame clips and hand-motion sequences."""

    def __init__(self, processed_dir: str | Path, split: str = "train", max_clips: int | None = None):
        self.processed_dir = Path(processed_dir)
        manifest_path = self.processed_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found at {manifest_path}. Run `python -m data.prepare` first."
            )

        with manifest_path.open("r", encoding="utf-8") as f:
            all_records: list[dict[str, Any]] = json.load(f)

        self.records = [r for r in all_records if r["split"] == split]
        if max_clips is not None:
            self.records = self.records[:max_clips]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        payload = torch.load(self.processed_dir / rec["path"], weights_only=True)
        # Normalize uint8 frames to float32 [0, 1]
        frames = payload["frames"].float() / 255.0
        hand_motion = payload["hand_motion"].float()
        return {
            "clip_id": rec["clip_id"],
            "video_id": rec["video_id"],
            "frames": frames,
            "hand_motion": hand_motion,
            "narration": rec.get("narration", ""),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare EPIC-KITCHENS-100 clips for V-JEPA 2.")
    parser.add_argument("--video_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--annotations_dir", type=Path, default=Path("data/annotations"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_clips_per_video", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        video_dir=args.video_dir,
        annotations_dir=args.annotations_dir,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        stride=args.stride,
        image_size=args.image_size,
        max_clips_per_video=args.max_clips_per_video,
        seed=args.seed,
    )
