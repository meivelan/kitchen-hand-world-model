# Kitchen Hand World Model (`kitchen-hand-wm`)

A hand-conditioned kitchen world model built on top of **V-JEPA 2** (`facebook/vjepa2-vitl-fpc64-256`) with **LoRA** (`peft`) and trained on **EPIC-KITCHENS-100** egocentric kitchen videos.

## Stack Overview

- **Base Model**: [`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) loaded via Hugging Face `transformers` (encoder + predictor), adapted with **LoRA** (`peft`).
  - Uses **16-frame clips** to fit within free/single-GPU memory constraints.
  - Skips V-JEPA 2-AC (ViT-giant trained on robot trajectories) in favor of the lighter ViT-Large backbone.
- **Dataset**: [EPIC-KITCHENS-100](https://epic-kitchens.github.io/2022) (start with 10–20 videos, holding whole videos out for testing, plus custom phone clips for an out-of-distribution demo).
  - Fetch specific videos with [`epic-kitchens-download-scripts`](https://github.com/epic-kitchens/epic-kitchens-download-scripts).
  - Use [`EPIC-Kitchens-100-Annotations`](https://github.com/epic-kitchens/EPIC-Kitchens-100-Annotations) for action labels and automatic hand/object bounding boxes (no separate hand tracker required).

## Repository Structure

```text
kitchen-hand-WM/
├── data/
│   └── prepare.py       # Cut 16-frame clips, extract hand-motion tensors from annotations
├── src/
│   ├── model.py         # V-JEPA 2 + LoRA + hand-motion conditioning projection
│   ├── train.py         # Training loop (single-clip check, 10-clip overfit, full subset)
│   └── eval.py          # Evaluation: untuned vs. tuned vs. no-change vs. shuffled hands
├── notebooks/
│   └── demo.ipynb       # Interactive sanity check & phone-clip rollout demo
├── pyproject.toml
└── README.md
```

## Order of Work

1. **Sanity check**: Pass one 16-frame clip through the pretrained V-JEPA 2 encoder and predictor.
2. **Overfit test**: Overfit on ~10 clips (`python -m src.train --max_clips 10 --epochs 50`) to verify loss convergence and conditioning wiring.
3. **Full subset training**: Train on the 10–20 video subset with whole videos held out for validation/testing.
4. **Baselines & Comparisons** (`src/eval.py`):
   - **Untuned**: Pretrained V-JEPA 2 predictor without LoRA or hand conditioning.
   - **No-change**: Predict next latent state = current latent state (persistence baseline).
   - **Shuffled hands**: Trained model evaluated with mismatched/shuffled hand-motion vectors to verify conditioning sensitivity.
5. **Extra Demo**: Run inference on your own phone-recorded kitchen clips in `notebooks/demo.ipynb`.

## Setup

```bash
# Using uv (recommended) or pip
uv sync
# or: pip install -e ".[dev]"
```

Place downloaded EPIC-KITCHENS-100 videos under `data/raw/` and annotation CSV/PKL files under `data/annotations/`, then run:

```bash
python -m data.prepare --video_dir data/raw --annotations_dir data/annotations --output_dir data/processed
```

## Results

_TBD — populate after running `src/eval.py`._

| Model / Baseline | Latent Prediction MSE ↓ | Cosine Similarity ↑ | Notes |
| --- | --- | --- | --- |
| No-change baseline | - | - | |
| Untuned V-JEPA 2 | - | - | |
| Tuned + Shuffled Hands | - | - | |
| **Tuned + Hand Motion (Ours)** | - | - | |

## Known Limitations & Failure Modes

- **Head-camera motion**: EPIC-KITCHENS-100 is recorded from a head-mounted camera. Because the camera moves with the wearer's head, observed 2D hand motion in image coordinates mixes actual hand articulation/translation with ego-motion (head rotation/translation).
- **16-frame horizon**: Clipping to 16 frames saves GPU memory compared to the 64-frame pretraining context, which limits long-horizon temporal context.
- **Automatic bounding boxes**: EPIC-KITCHENS-100 hand/object boxes are automatically generated and can contain occasional detection dropouts or jitter.

## License & Attribution

- Dataset: [EPIC-KITCHENS-100](https://epic-kitchens.github.io/2022) is licensed under **CC BY-NC 4.0** (non-commercial use only). Please credit the EPIC-KITCHENS-100 authors when publishing or sharing results.
- Base model & code references: [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) and [`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256).
