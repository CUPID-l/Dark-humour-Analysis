"""Multimodal encoder models package."""

from multimodal.models.clip_encoder import CLIPEncoder
from multimodal.models.roberta_encoder import RoBERTaEncoder
from multimodal.models.bilstm_encoder import BiLSTMAttentionEncoder
from multimodal.models.fusion import (
    MultimodalDarkHumorModel,
    FusionMLP,
    MultiTaskLoss,
)

__all__ = [
    "CLIPEncoder",
    "RoBERTaEncoder",
    "BiLSTMAttentionEncoder",
    "MultimodalDarkHumorModel",
    "FusionMLP",
    "MultiTaskLoss",
]
