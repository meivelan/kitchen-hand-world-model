"""V-JEPA 2 + LoRA + Robot Action/State Conditioning wrapper.

Loads `facebook/vjepa2-vitl-fpc64-256` via Hugging Face `transformers`, applies LoRA
adapters via `peft`, and injects a learned action/state conditioning projection into
the predictor's latent space.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    lora_target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    use_lora: bool = True
    use_action_conditioning: bool = True
    freeze_encoder: bool = True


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

        self.processor = AutoVideoProcessor.from_pretrained(cfg.model_id)
        self.backbone = AutoModel.from_pretrained(cfg.model_id)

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
        action_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the V-JEPA 2 predictor conditioned on `action_cond`."""
        conditioned = context_latents
        if self.action_encoder is not None and action_cond is not None:
            action_emb = self.action_encoder(action_cond)
            conditioned = conditioned + action_emb

        if hasattr(self.backbone, "predictor"):
            pred_out = self.backbone.predictor(conditioned)
            return pred_out.last_hidden_state if hasattr(pred_out, "last_hidden_state") else pred_out
        return conditioned

    def forward(
        self,
        frames: torch.Tensor,
        action_cond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute predicted future latents and target future latents for a 16-frame clip."""
        t_ctx = self.cfg.context_frames
        ctx_frames = frames[:, :t_ctx]
        tgt_frames = frames[:, t_ctx:]

        with torch.no_grad():
            ctx_latents = self.encode_frames(ctx_frames)
            tgt_latents = self.encode_frames(tgt_frames)

        pred_latents = self.predict_future_latents(ctx_latents, action_cond=action_cond)

        if pred_latents.shape[1] != tgt_latents.shape[1]:
            n = min(pred_latents.shape[1], tgt_latents.shape[1])
            pred_latents = pred_latents[:, :n]
            tgt_latents = tgt_latents[:, :n]

        loss = F.mse_loss(pred_latents, tgt_latents)
        cos_sim = F.cosine_similarity(pred_latents, tgt_latents, dim=-1).mean()
        return {
            "loss": loss,
            "cosine_sim": cos_sim,
            "pred_latents": pred_latents,
            "tgt_latents": tgt_latents,
            "ctx_latents": ctx_latents,
        }
