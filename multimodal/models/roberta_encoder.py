"""
Phase 2, Step 2.2 — DistilRoBERTa Encoder Wrapper (Frozen)
============================================================
Wraps our already humor-tuned DistilRoBERTa model as a frozen feature extractor.

  - Branch 3: DistilRoBERTa → 768-dim [CLS] embedding
  - Model loaded from `model_output/final_model/` (fine-tuned on humor detection)
  - Frozen — no gradient computation

Why DistilRoBERTa?
  - Already fine-tuned on Clean/Dark/Dirty/News humor classification from prior work
  - [CLS] token captures domain-specific humor semantics
  - 768-dim is richer than CLIP's 512-dim for text-only features
  - Frozen to prevent catastrophic forgetting of humor knowledge

Usage:
    encoder = RoBERTaEncoder(device="cuda")
    text_emb = encoder.encode(text_list)  # (B, 768)
"""

import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, AutoModel


# Default model path — our humor-tuned checkpoint
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "model_output" / "final_model"
)


class RoBERTaEncoder(nn.Module):
    """
    Frozen DistilRoBERTa encoder — humor-tuned [CLS] embeddings.
    """

    EMBED_DIM = 768

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        max_length: int = 128,
    ):
        super().__init__()
        self.device = device
        self.max_length = max_length

        model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

        if model_path.exists():
            print(f"[RoBERTa] Loading humor-tuned model from {model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModel.from_pretrained(str(model_path))
        else:
            # Fallback to base distilroberta if local model not found
            fallback = "distilroberta-base"
            print(f"[RoBERTa] Local model not found at {model_path}")
            print(f"[RoBERTa] Falling back to {fallback}")
            self.tokenizer = AutoTokenizer.from_pretrained(fallback)
            self.model = AutoModel.from_pretrained(fallback)

        self.model = self.model.to(device)

        # Freeze ALL parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self._total_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        """
        Encode batch of text strings using DistilRoBERTa.

        Args:
            texts: List of B raw text strings.

        Returns:
            (B, 768) [CLS] token embeddings.
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        outputs = self.model(**encoded)

        # Extract [CLS] token embedding (first token)
        cls_emb = outputs.last_hidden_state[:, 0, :]  # (B, 768)
        return cls_emb

    def param_count(self) -> dict:
        """Report parameter counts."""
        return {
            "total": self._total_params,
            "trainable": 0,  # all frozen
        }


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== DistilRoBERTa Encoder Test ===\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    encoder = RoBERTaEncoder(device=device)
    counts = encoder.param_count()
    print(f"Total params:     {counts['total'] / 1e6:.1f}M")
    print(f"Trainable params: {counts['trainable']}")

    # Test
    texts = [
        "When you realize it's Monday again",
        "She said she was 18 in dog years",
        "A normal sunset photo",
    ]

    emb = encoder.encode(texts)
    print(f"\nText embedding: {emb.shape}, dtype={emb.dtype}")
    print(f"L2 norms: {emb.norm(dim=-1).tolist()}")

    # Pairwise cosine similarity
    normed = emb / emb.norm(dim=-1, keepdim=True)
    sim = normed @ normed.T
    print(f"\nCosine similarity matrix:")
    for i, t in enumerate(texts):
        print(f"  [{i}] '{t[:40]}'")
    print(f"  {sim}")

    print("\nDone.")
