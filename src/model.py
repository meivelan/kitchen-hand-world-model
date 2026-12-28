"""V-JEPA 2 + LoRA + Hand-Motion Conditioning wrapper.

Loads `facebook/vjepa2-vitl-fpc64-256` via Hugging Face `transformers`, applies LoRA
adapters via `peft`, and injects a learned hand-motion conditioning projection into
the predictor's latent space.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoVideoProcessor


DEFAULT_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"


@dataclass
class ModelConfig:
    model_id: str = DEFAULT_MODEL_ID
    hand_motion_dim: int = 20
    context_frames: int = 8  # First 8 frames predict the next 8 frames (16-frame clip)
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    use_lora: bool = True
    use_hand_conditioning: bool = True
    freeze_encoder: bool = True


class HandMotionEncoder(nn.Module):
    """Projects per-frame hand-motion vectors (B, T, D_in) into predictor latent dim."""

    def __init__(self, input_dim: int, hidden_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, hand_motion: torch.Tensor) -> torch.Tensor:
        # Pool across time or return per-step tokens; here we pool to a single
        # conditioning vector (B, 1, embed_dim) that broadcasts across spatial tokens.
        tokens = self.net(hand_motion)
        return tokens.mean(dim=1, keepdim=True)


class HandConditionedVJEPA2(nn.Module):
    """World model predicting future V-JEPA 2 latents conditioned on hand motion."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.processor = AutoVideoProcessor.from_pretrained(cfg.model_id)
        self.backbone = AutoModel.from_pretrained(cfg.model_id)

        if cfg.freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Apply LoRA to the predictor (or full backbone if predictor is not separate)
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
        self.hand_encoder = (
            HandMotionEncoder(
                input_dim=cfg.hand_motion_dim,
                hidden_dim=embed_dim // 2,
                embed_dim=embed_dim,
            )
            if cfg.use_hand_conditioning
            else None
        )

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode video frames (B, T, C, H, W) in [0, 1] into V-JEPA 2 patch latents.

        Note: Depending on your exact `transformers` V-JEPA 2 version, verify the
        expected input argument name (`pixel_values_videos` vs `pixel_values`).
        """
        inputs = {"pixel_values_videos": frames}
        if hasattr(self.backbone, "get_vision_features"):
            return self.backbone.get_vision_features(**inputs)
        outputs = self.backbone(**inputs)
        return outputs.last_hidden_state

    def predict_future_latents(
        self,
        context_latents: torch.Tensor,
        hand_motion: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the V-JEPA 2 predictor conditioned on `hand_motion`.

        Args:
            context_latents: (B, N_ctx, D) encoded context tokens.
            hand_motion: (B, T, D_hand) hand state/delta sequence.
        """
        conditioned = context_latents
        if self.hand_encoder is not None and hand_motion is not None:
            hand_emb = self.hand_encoder(hand_motion)
            conditioned = conditioned + hand_emb

        if hasattr(self.backbone, "predictor"):
            pred_out = self.backbone.predictor(conditioned)
            return pred_out.last_hidden_state if hasattr(pred_out, "last_hidden_state") else pred_out
        return conditioned

    def forward(
        self,
        frames: torch.Tensor,
        hand_motion: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute predicted future latents and target future latents for a 16-frame clip."""
        t_ctx = self.cfg.context_frames
        ctx_frames = frames[:, :t_ctx]
        tgt_frames = frames[:, t_ctx:]

        with torch.no_grad():
            ctx_latents = self.encode_frames(ctx_frames)
            tgt_latents = self.encode_frames(tgt_frames)

        pred_latents = self.predict_future_latents(ctx_latents, hand_motion=hand_motion)

        # Align token counts if predictor output length differs from target encoder tokens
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
