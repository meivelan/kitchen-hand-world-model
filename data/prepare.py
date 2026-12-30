"""Download and prepare `lerobot/droid_100` 16-frame clips with action/state tensors.

Downloads `lerobot/droid_100` (LeRobot v2.0 format) via `huggingface_hub` into `--raw_dir`,
reads per-episode parquet trajectories (`observation.state`, `action`) and MP4 camera
streams (`observation.images.<camera>`), and writes 16-frame clips to `--output_dir`.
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
from huggingface_hub import snapshot_download
from torch.utils.data import Dataset
from tqdm import tqdm


DEFAULT_REPO_ID = "lerobot/droid_100"
DEFAULT_CAMERA = "exterior_image_1_left"
STATE_DIM = 7
ACTION_DIM = 7
ACTION_COND_DIM = STATE_DIM + ACTION_DIM  # 14: [observation.state (7), action (7)]


@dataclass
class ClipRecord:
    clip_id: str
    episode_index: int
    split: str
    start_frame: int
    end_frame: int
    task_index: int
    path: str


def download_droid_100(raw_dir: Path, repo_id: str = DEFAULT_REPO_ID) -> Path:
    """Download `lerobot/droid_100` from Hugging Face Hub if not already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    info_path = raw_dir / "meta" / "info.json"
    if info_path.exists():
        return raw_dir

    print(f"Downloading {repo_id} to {raw_dir}...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(raw_dir),
    )
    return raw_dir


def _sample_with_pyav(
    video_path: Path,
    start_frame: int,
    num_frames: int,
    stride: int,
    image_size: int,
) -> np.ndarray:
    """Decode frames using PyAV (handles AV1-encoded LeRobot videos reliably)."""
    import av

    needed = {start_frame + i * stride: i for i in range(num_frames)}
    max_idx = start_frame + (num_frames - 1) * stride
    collected: dict[int, np.ndarray] = {}

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx in needed:
                rgb = frame.to_ndarray(format="rgb24")
                resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
                collected[idx] = resized
            if idx >= max_idx:
                break

    if len(collected) < num_frames:
        raise ValueError(
            f"PyAV: clip starting at {start_frame} in {video_path.name} yielded {len(collected)}/{num_frames} frames."
        )
    frames = [collected[start_frame + i * stride] for i in range(num_frames)]
    return np.stack(frames, axis=0).transpose(0, 3, 1, 2)


def sample_clip_frames(
    video_path: Path,
    start_frame: int,
    num_frames: int = 16,
    stride: int = 1,
    image_size: int = 256,
) -> np.ndarray:
    """Read `num_frames` RGB frames from `video_path` at `stride` and resize to `image_size`."""
    try:
        return _sample_with_pyav(video_path, start_frame, num_frames, stride, image_size)
    except ImportError:
        pass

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
    return np.stack(frames, axis=0).transpose(0, 3, 1, 2)


def split_episodes(
    episode_indices: list[int],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[int, str]:
    """Assign whole episodes to train/val/test so no trajectory leaks across splits."""
    rng = np.random.default_rng(seed)
    unique_eps = sorted(set(episode_indices))
    rng.shuffle(unique_eps)

    n = len(unique_eps)
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_ratio))) if n >= 2 else 0

    mapping: dict[int, str] = {}
    for i, ep in enumerate(unique_eps):
        if i < n_test:
            mapping[ep] = "test"
        elif i < n_test + n_val:
            mapping[ep] = "val"
        else:
            mapping[ep] = "train"
    return mapping


def _resolve_episode_paths(
    raw_dir: Path,
    episode_index: int,
    camera: str,
    chunks_size: int = 1000,
) -> tuple[Path, Path]:
    chunk = episode_index // chunks_size
    parquet_path = raw_dir / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"
    video_path = (
        raw_dir
        / "videos"
        / f"chunk-{chunk:03d}"
        / f"observation.images.{camera}"
        / f"episode_{episode_index:06d}.mp4"
    )
    return parquet_path, video_path


def _decode_needed_frames_pyav(
    video_path: Path,
    needed_indices: set[int],
    image_size: int,
) -> dict[int, np.ndarray]:
    """Decode a set of frame indices from `video_path` in a single sequential PyAV pass."""
    import av

    if not needed_indices:
        return {}

    max_idx = max(needed_indices)
    collected: dict[int, np.ndarray] = {}

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx in needed_indices:
                rgb = frame.to_ndarray(format="rgb24")
                collected[idx] = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
            if idx >= max_idx:
                break

    return collected


def _prepare_v3(
    raw_dir: Path,
    output_dir: Path,
    info: dict[str, Any],
    camera: str,
    num_frames: int,
    stride: int,
    clip_stride: int,
    image_size: int,
    max_episodes: int | None,
    max_clips_per_episode: int,
    seed: int,
) -> list[ClipRecord]:
    """Prepare clips from LeRobot v3.0 sharded parquet + shared MP4 files."""
    fps = float(info.get("fps", 15))
    video_key = f"observation.images.{camera}"

    ep_files = sorted((raw_dir / "meta" / "episodes").rglob("*.parquet"))
    ep_meta = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
    ep_meta = ep_meta.sort_values("episode_index").reset_index(drop=True)
    if max_episodes is not None:
        ep_meta = ep_meta.head(max_episodes)

    episode_indices = [int(e) for e in ep_meta["episode_index"].tolist()]
    episode_splits = split_episodes(episode_indices, seed=seed)

    data_files = sorted((raw_dir / "data").rglob("*.parquet"))
    all_df = pd.concat([pd.read_parquet(p) for p in data_files], ignore_index=True)

    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    span = (num_frames - 1) * stride + 1

    # Group planned clips by shared MP4 path so each MP4 is decoded in one pass
    video_jobs: dict[Path, list[dict[str, Any]]] = {}
    needed_by_video: dict[Path, set[int]] = {}

    chunk_col = f"videos/{video_key}/chunk_index"
    file_col = f"videos/{video_key}/file_index"
    ts_col = f"videos/{video_key}/from_timestamp"

    for _, ep_row in ep_meta.iterrows():
        ep = int(ep_row["episode_index"])
        ep_df = all_df[all_df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
        n_rows = len(ep_df)
        if n_rows < span:
            continue

        v_chunk = int(ep_row[chunk_col]) if chunk_col in ep_row else 0
        v_file = int(ep_row[file_col]) if file_col in ep_row else 0
        from_ts = float(ep_row[ts_col]) if ts_col in ep_row else 0.0
        ep_video_offset = int(round(from_ts * fps))

        video_path = raw_dir / "videos" / video_key / f"chunk-{v_chunk:03d}" / f"file-{v_file:03d}.mp4"
        if not video_path.exists():
            continue

        states = np.stack(ep_df["observation.state"].to_numpy()).astype(np.float32)
        actions = np.stack(ep_df["action"].to_numpy()).astype(np.float32)
        action_cond_full = np.concatenate([states, actions], axis=-1)

        starts = list(range(0, n_rows - span + 1, clip_stride))[:max_clips_per_episode]
        for start_frame in starts:
            local_indices = [start_frame + i * stride for i in range(num_frames)]
            global_indices = [ep_video_offset + f for f in local_indices]
            task_index = int(ep_df["task_index"].iloc[start_frame]) if "task_index" in ep_df.columns else -1

            video_jobs.setdefault(video_path, []).append(
                {
                    "ep": ep,
                    "start_frame": start_frame,
                    "end_frame": local_indices[-1],
                    "global_indices": global_indices,
                    "action_cond": action_cond_full[local_indices],
                    "task_index": task_index,
                }
            )
            needed_by_video.setdefault(video_path, set()).update(global_indices)

    records: list[ClipRecord] = []
    for video_path, jobs in tqdm(video_jobs.items(), desc=f"Decoding {camera}"):
        decoded = _decode_needed_frames_pyav(video_path, needed_by_video[video_path], image_size)
        for job in jobs:
            g_idxs = job["global_indices"]
            if not all(idx in decoded for idx in g_idxs):
                continue
            frames = np.stack([decoded[idx] for idx in g_idxs], axis=0).transpose(0, 3, 1, 2)
            ep = job["ep"]
            start_frame = job["start_frame"]
            clip_id = f"ep{ep:04d}_f{start_frame:05d}"
            clip_path = clips_dir / f"{clip_id}.pt"
            torch.save(
                {
                    "frames": torch.from_numpy(frames),
                    "action_cond": torch.from_numpy(job["action_cond"]),
                },
                clip_path,
            )
            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    episode_index=ep,
                    split=episode_splits[ep],
                    start_frame=start_frame,
                    end_frame=job["end_frame"],
                    task_index=job["task_index"],
                    path=str(clip_path.relative_to(output_dir)),
                )
            )

    return records


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    camera: str = DEFAULT_CAMERA,
    num_frames: int = 16,
    stride: int = 1,
    clip_stride: int = 16,
    image_size: int = 256,
    max_episodes: int | None = None,
    max_clips_per_episode: int = 10,
    seed: int = 42,
) -> list[ClipRecord]:
    """Download `lerobot/droid_100` (if needed) and save 16-frame clips + manifest."""
    download_droid_100(raw_dir, repo_id=repo_id)

    info_path = raw_dir / "meta" / "info.json"
    with info_path.open("r", encoding="utf-8") as f:
        info = json.load(f)

    if (raw_dir / "meta" / "episodes").exists():
        records = _prepare_v3(
            raw_dir=raw_dir,
            output_dir=output_dir,
            info=info,
            camera=camera,
            num_frames=num_frames,
            stride=stride,
            clip_stride=clip_stride,
            image_size=image_size,
            max_episodes=max_episodes,
            max_clips_per_episode=max_clips_per_episode,
            seed=seed,
        )
        total_eps = len({r.episode_index for r in records})
    else:
        total_episodes = int(info.get("total_episodes", 100))
        chunks_size = int(info.get("chunks_size", 1000))
        episode_indices = list(range(total_episodes))
        if max_episodes is not None:
            episode_indices = episode_indices[:max_episodes]

        episode_splits = split_episodes(episode_indices, seed=seed)

        clips_dir = output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        records = []

        span = (num_frames - 1) * stride + 1
        for ep in tqdm(episode_indices, desc=f"Preparing {repo_id} ({camera})"):
            parquet_path, video_path = _resolve_episode_paths(raw_dir, ep, camera, chunks_size)
            if not parquet_path.exists() or not video_path.exists():
                continue

            df = pd.read_parquet(parquet_path)
            n_rows = len(df)
            if n_rows < span:
                continue

            states = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
            actions = np.stack(df["action"].to_numpy()).astype(np.float32)
            action_cond_full = np.concatenate([states, actions], axis=-1)

            starts = list(range(0, n_rows - span + 1, clip_stride))[:max_clips_per_episode]
            for start_frame in starts:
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

                action_cond = action_cond_full[frame_indices]
                task_index = int(df["task_index"].iloc[start_frame]) if "task_index" in df.columns else -1
                clip_id = f"ep{ep:04d}_f{start_frame:05d}"
                clip_path = clips_dir / f"{clip_id}.pt"
                torch.save(
                    {
                        "frames": torch.from_numpy(frames),
                        "action_cond": torch.from_numpy(action_cond),
                    },
                    clip_path,
                )
                records.append(
                    ClipRecord(
                        clip_id=clip_id,
                        episode_index=ep,
                        split=episode_splits[ep],
                        start_frame=start_frame,
                        end_frame=frame_indices[-1],
                        task_index=task_index,
                        path=str(clip_path.relative_to(output_dir)),
                    )
                )
        total_eps = len(episode_indices)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    if not records:
        raise RuntimeError(
            f"No clips were extracted from {raw_dir}. "
            "Ensure `av` (PyAV) is installed for AV1 video decoding and check that "
            "data/ and videos/ exist under --raw_dir."
        )

    print(f"Saved {len(records)} clips across {total_eps} episodes to {output_dir}")
    return records


class DroidActionDataset(Dataset):
    """PyTorch Dataset returning 16-frame clips and 14-dim state/action sequences."""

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
        if not self.records:
            raise ValueError(
                f"0 clips found for split='{split}' in {manifest_path}. "
                "Re-run `python -m data.prepare` and verify clips were extracted."
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        payload = torch.load(self.processed_dir / rec["path"], weights_only=True)
        frames = payload["frames"].float() / 255.0
        action_cond = payload["action_cond"].float()
        return {
            "clip_id": rec["clip_id"],
            "episode_index": rec["episode_index"],
            "task_index": rec.get("task_index", -1),
            "frames": frames,
            "action_cond": action_cond,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare lerobot/droid_100 clips for V-JEPA 2.")
    parser.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw/droid_100"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--camera",
        type=str,
        default=DEFAULT_CAMERA,
        choices=["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"],
    )
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--clip_stride", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--max_clips_per_episode", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        camera=args.camera,
        num_frames=args.num_frames,
        stride=args.stride,
        clip_stride=args.clip_stride,
        image_size=args.image_size,
        max_episodes=args.max_episodes,
        max_clips_per_episode=args.max_clips_per_episode,
        seed=args.seed,
    )
