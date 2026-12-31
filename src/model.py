"""V-JEPA 2 + LoRA + Robot Action/State Conditioning wrapper.

Loads `facebook/vjepa2-vitl-fpc64-256` via Hugging Face `transformers`, applies LoRA
adapters via `peft`, and injects a learned action/state conditioning projection into
the predictor's latent space.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoVideoProcessor

from data.prepare import ACTION_COND_DIM


DEFAULT_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"


@dataclass
class ModelConfig:
    model_id: str = DEFAULT_MODEL_ID
    action_dim: int = ACTION_COND_DIM  # 14: [observation.state (7), action (7)]
    context_frames: int = 8  # First 8 frames predict the next 8 frames (16-frame clip)
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("query", "value")
    use_lora: bool = True
    use_action_conditioning: bool = True
    freeze_encoder: bool = True
    cache_dir: str | None = None


def resolve_cache_dir(cache_dir: str | Path | None = None) -> str | None:
    """Use `<repo>/models` locally so weights don't go to `~/`, and default HF cache on Kaggle."""
    if cache_dir is not None:
        path = Path(cache_dir)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    is_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").exists()
    if is_kaggle:
        return None

    local_models_dir = Path(__file__).resolve().parent.parent / "models"
    local_models_dir.mkdir(parents=True, exist_ok=True)
    return str(local_models_dir)


class ActionEncoder(nn.Module):
    """Projects per-frame state/action vectors (B, T, D_in) into predictor latent dim."""

    def __init__(self, input_dim: int, hidden_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, action_cond: torch.Tensor) -> torch.Tensor:
        tokens = self.net(action_cond)
        return tokens.mean(dim=1, keepdim=True)


class ActionConditionedVJEPA2(nn.Module):
    """World model predicting future V-JEPA 2 latents conditioned on robot actions."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        cache_dir = resolve_cache_dir(cfg.cache_dir)
        self.processor = AutoVideoProcessor.from_pretrained(cfg.model_id, cache_dir=cache_dir)
        self.backbone = AutoModel.from_pretrained(cfg.model_id, cache_dir=cache_dir)

        if cfg.freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if cfg.use_lora:
            target = getattr(self.backbone, "predictor", self.backbone)
            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=list(cfg.lora_target_modules),
                bias="none",
            )
            peft_target = get_peft_model(target, lora_cfg)
            if hasattr(self.backbone, "predictor"):
                self.backbone.predictor = peft_target
            else:
                self.backbone = peft_target

        embed_dim = getattr(self.backbone.config, "hidden_size", 1024)
        self.action_encoder = (
            ActionEncoder(
                input_dim=cfg.action_dim,
                hidden_dim=embed_dim // 2,
                embed_dim=embed_dim,
            )
            if cfg.use_action_conditioning
            else None
        )

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode video frames (B, T, C, H, W) in [0, 1] into V-JEPA 2 patch latents."""
        inputs = {"pixel_values_videos": frames}
        if hasattr(self.backbone, "get_vision_features"):
            return self.backbone.get_vision_features(**inputs)
        outputs = self.backbone(**inputs)
        return outputs.last_hidden_state

    def predict_future_latents(
        self,
        context_latents: torch.Tensor,
        total_tokens: int,
        action_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the V-JEPA 2 predictor conditioned on `action_cond`."""
        bsz, n_ctx, _ = context_latents.shape
        device = context_latents.device

        conditioned = context_latents
        if self.action_encoder is not None and action_cond is not None:
            action_emb = self.action_encoder(action_cond)
            conditioned = conditioned + action_emb

        if hasattr(self.backbone, "predictor"):
            context_mask = [torch.arange(0, n_ctx, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)]
            target_mask = [
                torch.arange(n_ctx, total_tokens, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            ]
            pred_out = self.backbone.predictor(
                conditioned,
                context_mask=context_mask,
                target_mask=target_mask,
            )
            return pred_out.last_hidden_state if hasattr(pred_out, "last_hidden_state") else pred_out
        return conditioned

    def forward(
        self,
        frames: torch.Tensor,
        action_cond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute predicted future latents and target future latents for a 16-frame clip."""
        with torch.no_grad():
            full_latents = self.encode_frames(frames)

        total_tokens = full_latents.shape[1]
        n_ctx = total_tokens // 2
        n_tgt = total_tokens - n_ctx

        ctx_latents = full_latents[:, :n_ctx]
        tgt_latents = full_latents[:, n_ctx:]

        pred_latents = self.predict_future_latents(
            ctx_latents,
            total_tokens=total_tokens,
            action_cond=action_cond,
        )

        # VJEPA2Predictor outputs concatenated [context, target] tokens; keep target predictions
        if pred_latents.shape[1] > n_tgt:
            pred_latents = pred_latents[:, -n_tgt:]
        elif pred_latents.shape[1] < n_tgt:
            tgt_latents = tgt_latents[:, : pred_latents.shape[1]]

        loss = F.mse_loss(pred_latents, tgt_latents)
        cos_sim = F.cosine_similarity(pred_latents, tgt_latents, dim=-1).mean()
        return {
            "loss": loss,
            "cosine_sim": cos_sim,
            "pred_latents": pred_latents,
            "tgt_latents": tgt_latents,
            "ctx_latents": ctx_latents,
        }
