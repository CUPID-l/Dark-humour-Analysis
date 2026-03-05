"""
Phase 2, Step 2.1 — CLIP Encoder Wrapper (Frozen)
===================================================
Wraps OpenAI CLIP ViT-B/32 as a frozen feature extractor providing:
  - Branch 1: Image encoder → 512-dim
  - Branch 2: Text encoder  → 512-dim

Both branches are FROZEN (no gradients). Outputs are L2-normalized
embeddings in CLIP's shared image-text space.

CLIP provides:
  - Rich visual features trained on 400M image-text pairs
  - Cross-modal alignment (text and image share the same embedding space)
  - Zero-shot understanding of visual concepts, text-in-image, meme templates

Usage:
    encoder = CLIPEncoder(device="cuda")
    img_emb  = encoder.encode_image(image_tensor)    # (B, 512)
    txt_emb  = encoder.encode_text(text_list)         # (B, 512)
"""

import clip
import torch
import torch.nn as nn
from PIL import Image


class CLIPEncoder(nn.Module):
    """
    Frozen CLIP ViT-B/32 encoder.
    Provides separate image and text encoding branches.
    """

    MODEL_NAME = "ViT-B/32"
    EMBED_DIM = 512

    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.device = device

        # Load CLIP model and preprocessing
        self.model, self.preprocess = clip.load(self.MODEL_NAME, device=device)

        # Freeze ALL parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self._image_params = sum(p.numel() for p in self.model.visual.parameters())
        self._text_params = sum(
            p.numel() for p in self.model.parameters()
        ) - self._image_params

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode batch of images.

        Args:
            images: (B, 3, 224, 224) float tensor, already preprocessed
                    with CLIP normalization (our Dataset class handles this).

        Returns:
            (B, 512) L2-normalized image embeddings.
        """
        images = images.to(self.device)
        features = self.model.encode_image(images)  # (B, 512)
        features = features.float()  # CLIP returns float16 on GPU
        features = features / features.norm(dim=-1, keepdim=True)
        return features

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """
        Encode batch of text strings.

        Args:
            texts: List of B raw text strings.

        Returns:
            (B, 512) L2-normalized text embeddings.
        """
        tokens = clip.tokenize(texts, truncate=True).to(self.device)
        features = self.model.encode_text(tokens)  # (B, 512)
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True)
        return features

    def param_count(self) -> dict:
        """Report parameter counts."""
        return {
            "image_encoder": self._image_params,
            "text_encoder": self._text_params,
            "total": self._image_params + self._text_params,
            "trainable": 0,  # all frozen
        }


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== CLIP Encoder Test ===\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    encoder = CLIPEncoder(device=device)
    counts = encoder.param_count()
    print(f"Image encoder params: {counts['image_encoder'] / 1e6:.1f}M")
    print(f"Text encoder params:  {counts['text_encoder'] / 1e6:.1f}M")
    print(f"Total params:         {counts['total'] / 1e6:.1f}M")
    print(f"Trainable params:     {counts['trainable']}")

    # Test with dummy data
    dummy_img = torch.randn(2, 3, 224, 224)
    dummy_texts = ["a dark humor meme", "a cute cat picture"]

    img_emb = encoder.encode_image(dummy_img)
    txt_emb = encoder.encode_text(dummy_texts)

    print(f"\nImage embedding: {img_emb.shape}, dtype={img_emb.dtype}")
    print(f"Text embedding:  {txt_emb.shape}, dtype={txt_emb.dtype}")

    # Check L2 norm
    img_norms = img_emb.norm(dim=-1)
    txt_norms = txt_emb.norm(dim=-1)
    print(f"Image L2 norms:  {img_norms.tolist()}")
    print(f"Text L2 norms:   {txt_norms.tolist()}")

    # Cross-modal similarity
    sim = (img_emb @ txt_emb.T)
    print(f"\nCross-modal similarity matrix:")
    print(f"  {sim}")

    print("\nDone.")
