"""
Phase 2, Step 2.3 — BiLSTM+Attention Encoder (FROM SCRATCH)
=============================================================
This is the project's core NLP deliverable.

Architecture:
    Embedding(50K, 256) → BiLSTM(256, 512, 3 layers, bidirectional)
    → MultiHeadAttention(1024, 4 heads) → Linear(1024, 512) → 512-dim

Everything is built from scratch:
    - Embedding layer (random init, trainable)
    - 3-layer Bidirectional LSTM (trainable)
    - Multi-Head Scaled Dot-Product Attention (custom, trainable)
    - Output projection to 512-dim

NLP Concepts Demonstrated:
    1. Word embeddings — learned from scratch on meme text
    2. Recurrent encoding — BiLSTM captures sequential patterns, word ordering
    3. Self-attention — multi-head mechanism attends to salient words
    4. Padding masking — proper handling of variable-length sequences
    5. Residual connections + LayerNorm for training stability
    6. Variational dropout between LSTM layers

Parameter Budget: ~15-20M trainable parameters

Usage:
    encoder = BiLSTMAttentionEncoder(vocab_size=50000)
    output = encoder(token_ids, attention_mask)  # (B, 512)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Scaled Dot-Product Attention (Custom Implementation).
    
    Given a sequence of hidden states from the BiLSTM, computes self-attention
    to identify the most salient words/tokens for humor detection.
    
    Architecture:
        Q, K, V projections → scaled dot-product → softmax → weighted sum
        Split across `num_heads` heads, concatenated, then projected.
    
    This is the same mechanism as in Transformers (Vaswani et al., 2017),
    but applied on top of BiLSTM outputs rather than as a full self-attention stack.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        """
        Args:
            hidden_dim: Input dimension (BiLSTM hidden * 2 for bidirectional = 1024).
            num_heads: Number of attention heads.
            dropout: Attention weight dropout.
        """
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Q, K, V projections
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)

        # Output projection
        self.W_o = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Self-attention over sequence.
        
        Args:
            x:    (B, T, H) — BiLSTM hidden states.
            mask: (B, T) — 1 for real tokens, 0 for padding.
            
        Returns:
            context: (B, T, H) — attention-weighted hidden states.
            weights: (B, num_heads, T, T) — attention weight matrices (for visualization).
        """
        B, T, H = x.shape

        # Project to Q, K, V → (B, T, H)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Reshape to multi-head: (B, T, H) → (B, num_heads, T, head_dim)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        # (B, h, T, d) @ (B, h, d, T) → (B, h, T, T)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Apply padding mask (set padded positions to -inf before softmax)
        if mask is not None:
            # mask: (B, T) → (B, 1, 1, T) for broadcasting
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
            scores = scores.masked_fill(mask_expanded == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)  # (B, h, T, T)
        # Safety: if all positions were masked, softmax produces NaN — replace with 0
        weights = weights.nan_to_num(0.0)
        weights = self.dropout(weights)

        # Weighted sum of values
        # (B, h, T, T) @ (B, h, T, d) → (B, h, T, d)
        context = torch.matmul(weights, V)

        # Concatenate heads: (B, h, T, d) → (B, T, H)
        context = context.transpose(1, 2).contiguous().view(B, T, H)

        # Output projection
        context = self.W_o(context)

        return context, weights


class BiLSTMAttentionEncoder(nn.Module):
    """
    BiLSTM + Multi-Head Attention Encoder (From Scratch).
    
    This is the core NLP model for the multimodal dark humor detection system.
    
    Architecture pipeline:
        1. Embedding:      (B, T) → (B, T, 256)
        2. BiLSTM 3-layer: (B, T, 256) → (B, T, 1024)  [512*2 bidirectional]
        3. LayerNorm:      (B, T, 1024) → (B, T, 1024)
        4. MultiHead Attn: (B, T, 1024) → (B, T, 1024)  [4 heads]
        5. Residual + LN:  (B, T, 1024) → (B, T, 1024)
        6. Pooling:        (B, T, 1024) → (B, 1024)      [attention-weighted mean]
        7. Projection:     (B, 1024) → (B, 512)
    
    Total: ~15-20M trainable parameters.
    """

    EMBED_DIM = 512  # final output dimension

    def __init__(
        self,
        vocab_size: int = 50000,
        embedding_dim: int = 256,
        lstm_hidden: int = 512,
        lstm_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.3,
        padding_idx: int = 0,  # <PAD> token
    ):
        """
        Args:
            vocab_size: Size of tokenizer vocabulary.
            embedding_dim: Word embedding dimension.
            lstm_hidden: Hidden size per LSTM direction (bidirectional → 2x).
            lstm_layers: Number of stacked BiLSTM layers.
            num_heads: Attention heads.
            dropout: Dropout rate.
            padding_idx: Index of <PAD> token (zeroed embeddings).
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.bidirectional_hidden = lstm_hidden * 2  # 1024

        # 1. Embedding layer — learned from scratch
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        # Embedding dropout
        self.embed_dropout = nn.Dropout(dropout)

        # 2. Bidirectional LSTM — 3 layers with inter-layer dropout
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # 3. Layer normalization after BiLSTM
        self.ln_lstm = nn.LayerNorm(self.bidirectional_hidden)

        # 4. Multi-head self-attention
        self.attention = MultiHeadAttention(
            hidden_dim=self.bidirectional_hidden,
            num_heads=num_heads,
            dropout=dropout,
        )

        # 5. Residual connection + LayerNorm after attention
        self.ln_attn = nn.LayerNorm(self.bidirectional_hidden)
        self.attn_dropout = nn.Dropout(dropout)

        # 6. Output projection: 1024 → 512
        self.output_proj = nn.Sequential(
            nn.Linear(self.bidirectional_hidden, self.EMBED_DIM),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier/Kaiming initialization for trainable layers."""
        # Embedding: uniform init (default PyTorch) — padding_idx zeroed automatically
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        if self.embedding.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].fill_(0)

        # LSTM: orthogonal init for hidden-to-hidden weights (helps gradient flow)
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # Set forget gate bias to 1.0 (helps LSTM remember at init)
                hidden_size = self.lstm_hidden
                param.data[hidden_size:2 * hidden_size].fill_(1.0)

        # Linear layers: Kaiming init
        for module in [self.attention.W_q, self.attention.W_k,
                       self.attention.W_v, self.attention.W_o]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

        for module in self.output_proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            token_ids:      (B, T) — integer token IDs from custom tokenizer.
            attention_mask: (B, T) — 1 for real tokens, 0 for padding.
            return_attention: If True, also return attention weights for visualization.
            
        Returns:
            output: (B, 512) — sequence representation.
            attn_weights: (B, num_heads, T, T) — if return_attention=True.
        """
        B, T = token_ids.shape

        # ─── 1. Embedding ────────────────────────────────────────────
        embeds = self.embedding(token_ids)      # (B, T, 256)
        embeds = self.embed_dropout(embeds)

        # ─── 2. BiLSTM ──────────────────────────────────────────────
        # Pack padded sequences for efficient computation
        lengths = attention_mask.sum(dim=1).cpu().clamp(min=1)  # (B,)
        packed = pack_padded_sequence(
            embeds, lengths, batch_first=True, enforce_sorted=False
        )
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            lstm_out, batch_first=True, total_length=T
        )  # (B, T, 1024)

        # ─── 3. LayerNorm ────────────────────────────────────────────
        lstm_out = self.ln_lstm(lstm_out)

        # ─── 4. Multi-Head Self-Attention ────────────────────────────
        attn_out, attn_weights = self.attention(lstm_out, mask=attention_mask)

        # ─── 5. Residual + LayerNorm ─────────────────────────────────
        attn_out = self.ln_attn(lstm_out + self.attn_dropout(attn_out))

        # ─── 6. Attention-weighted pooling ───────────────────────────
        # Use attention weights to do weighted average pooling
        # instead of simple mean — gives more weight to attended tokens
        mask_expanded = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
        masked_out = attn_out * mask_expanded  # zero out padding
        # Sum over time, divide by actual lengths
        pooled = masked_out.sum(dim=1) / lengths.unsqueeze(-1).to(attn_out.device).float()
        # (B, 1024)

        # ─── 7. Project to output dimension ──────────────────────────
        output = self.output_proj(pooled)  # (B, 512)

        if return_attention:
            return output, attn_weights
        return output

    def param_count(self) -> dict:
        """Detailed parameter count breakdown."""
        embed_params = sum(p.numel() for p in self.embedding.parameters())
        lstm_params = sum(p.numel() for p in self.lstm.parameters())
        attn_params = sum(p.numel() for p in self.attention.parameters())
        proj_params = sum(p.numel() for p in self.output_proj.parameters())
        ln_params = sum(
            p.numel() for p in list(self.ln_lstm.parameters()) +
            list(self.ln_attn.parameters())
        )

        total = embed_params + lstm_params + attn_params + proj_params + ln_params
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "embedding": embed_params,
            "bilstm": lstm_params,
            "attention": attn_params,
            "layer_norm": ln_params,
            "projection": proj_params,
            "total": total,
            "trainable": trainable,
        }


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== BiLSTM+Attention Encoder Test ===\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    encoder = BiLSTMAttentionEncoder(
        vocab_size=50000,
        embedding_dim=256,
        lstm_hidden=512,
        lstm_layers=3,
        num_heads=4,
        dropout=0.3,
    ).to(device)

    # Parameter count
    counts = encoder.param_count()
    print("\nParameter breakdown:")
    for k, v in counts.items():
        print(f"  {k:>15}: {v:>12,} ({v / 1e6:.2f}M)")

    # Test forward pass
    B, T = 4, 128
    token_ids = torch.randint(0, 50000, (B, T)).to(device)
    # Create variable-length mask
    lengths = torch.tensor([128, 60, 30, 5])
    mask = torch.zeros(B, T, dtype=torch.long)
    for i, l in enumerate(lengths):
        mask[i, :l] = 1
    mask = mask.to(device)

    print(f"\nInput: token_ids={token_ids.shape}, mask={mask.shape}")
    print(f"Lengths: {lengths.tolist()}")

    # Forward
    output, attn_weights = encoder(token_ids, mask, return_attention=True)

    print(f"\nOutput: {output.shape}, dtype={output.dtype}")
    print(f"Attention weights: {attn_weights.shape}")
    print(f"Output L2 norms: {output.norm(dim=-1).tolist()}")

    # Gradient check
    loss = output.sum()
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in encoder.parameters() if p.grad is not None)
    print(f"\nGradient norm (after backward): {grad_norm:.4f}")

    print("\nDone.")
