# Action-Conditioned World Model (`kitchen-hand-wm`)

An action-conditioned physical world model built on **V-JEPA 2** (`facebook/vjepa2-vitl-fpc64-256`) with **LoRA** (`peft`), fine-tuned on real-world robot teleoperation episodes from **[`lerobot/droid_100`](https://huggingface.co/datasets/lerobot/droid_100)**.

## Stack Overview

- **Base Model**: [`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) loaded via Hugging Face `transformers` (encoder + predictor), adapted with **LoRA** (`peft`).
  - Uses **16-frame clips** to fit within single/free-GPU memory constraints.
  - Skips V-JEPA 2-AC (ViT-giant) in favor of the lighter ViT-Large backbone with a custom learned action-conditioning projection.
- **Dataset**: [`lerobot/droid_100`](https://huggingface.co/datasets/lerobot/droid_100) (100 real-world DROID teleoperation episodes, 15 FPS).
  - Multi-camera RGB feeds (`exterior_image_1_left`, `exterior_image_2_left`, `wrist_image_left`).
  - 7-DoF robot `action` + 7-DoF proprioceptive `observation.state` (14-dim conditioning vector per frame).
  - Split by **whole `episode_index`** into `train` / `val` / `test` so no episode leaks across splits.

## Repository Structure

```text
kitchen-hand-WM/
├── data/
│   └── prepare.py       # Download lerobot/droid_100, cut 16-frame clips + action/state tensors
├── src/
│   ├── model.py         # V-JEPA 2 + LoRA + action/state conditioning projection
│   ├── train.py         # Training loop (sanity check, 10-clip overfit, full training, last.pt resume)
│   └── eval.py          # Evaluation: no-change vs. untuned vs. shuffled actions vs. tuned
├── notebooks/
│   └── demo.ipynb       # Interactive sanity check & 1-step action scoring demo
├── pyproject.toml
└── README.md
```

## Order of Work

1. **Sanity check**: Pass one 16-frame clip through the pretrained V-JEPA 2 encoder and predictor (`python -m src.train --sanity_check`).
2. **Prepare data**: Download & slice `lerobot/droid_100` (`python -m data.prepare`).
3. **Overfit test**: Overfit on ~10 clips (`python -m src.train --max_clips 10 --epochs 50`) to verify loss convergence and action conditioning.
4. **Full training**: Train on the 100-episode subset with periodic `last.pt` checkpointing (`python -m src.train --epochs 20 --batch_size 4`).
5. **Baselines & Comparisons** (`python -m src.eval`):
   - **No-change**: Persistence baseline (future latent = context latent).
   - **Untuned V-JEPA 2**: Pretrained predictor without LoRA or action conditioning.
   - **Tuned + Shuffled Actions**: Trained model evaluated with mismatched/shuffled actions to verify conditioning sensitivity.
   - **Tuned + True Actions (Ours)**: Full action-conditioned model.

## Setup

```bash
# Using uv (recommended) or pip
uv sync
# or: pip install -e ".[dev]"

# Download & prepare lerobot/droid_100 (16-frame clips, exterior_image_1_left)
python -m data.prepare --output_dir data/processed --camera exterior_image_1_left
```

## Results

_TBD — populate after running `python -m src.eval`._

| Model / Baseline | Latent Prediction MSE ↓ | Cosine Similarity ↑ | Notes |
| --- | --- | --- | --- |
| No-change baseline | 10.3193  | 0.4678 | Lower bound for static scenes; fails when robot arm moves rapidly |
| Untuned V-JEPA 2 | 7.7345  | 0.5815 | Pretrained ViT-L predictor without domain adaptation or actions |
| Tuned + Shuffled Actions | 5.4834  | 0.6862 | Conditioning sensitivity check; gap vs. True Actions measures action reliance |
| **Tuned + True Actions (Ours)** | 5.4820  | 0.6863 | Best MSE/Cosine; e.g. "LoRA r=8, 20 epochs on 80 train episodes (16-frame clips) |

## Known Limitations & Failure Modes

- **16-frame horizon**: Clipping to 16 frames (~1.07s at 15 FPS) saves GPU memory compared to the 64-frame pretraining context, which limits long-horizon planning.
- **Single-camera view**: Conditioning on one exterior camera (`exterior_image_1_left`) can suffer from occlusion when the robot arm blocks the manipulated object; multi-view fusion (`wrist_image_left`) is a natural next step.
- **Latent-space evaluation**: Evaluating in V-JEPA 2 latent space measures semantic/physical predictability rather than pixel reconstruction.

## Attribution

- Dataset: [`lerobot/droid_100`](https://huggingface.co/datasets/lerobot/droid_100) (DROID / LeRobot).
- Base model & code references: [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) and [`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256).
