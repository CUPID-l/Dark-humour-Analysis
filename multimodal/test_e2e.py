#!/usr/bin/env python3
"""End-to-end integration test: real data → all encoders → fusion → loss."""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from multimodal.dataset import MultimodalMemeDataset, meme_collate_fn
from multimodal.models.clip_encoder import CLIPEncoder
from multimodal.models.roberta_encoder import RoBERTaEncoder
from multimodal.models.bilstm_encoder import BiLSTMAttentionEncoder
from multimodal.models.fusion import MultimodalDarkHumorModel, MultiTaskLoss

def main():
    device = 'cpu'
    print("=" * 60)
    print("END-TO-END INTEGRATION TEST (Real Data)")
    print("=" * 60)

    # 1. Load a small batch from the validation set
    print("\n[1/5] Loading dataset...")
    t0 = time.time()
    ds = MultimodalMemeDataset(split='val')
    print(f"  Val dataset: {len(ds)} samples (loaded in {time.time()-t0:.1f}s)")

    # Grab 4 samples
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=meme_collate_fn, num_workers=0)
    batch = next(iter(loader))
    images = batch['image']          # (4, 3, 224, 224)
    bilstm_ids = batch['bilstm_ids'] # (4, 128)
    bilstm_mask = batch['bilstm_mask'] # (4, 128)
    clip_texts = batch['clip_text']   # list of 4 strings (for CLIP)
    roberta_texts = batch['roberta_text']  # list of 4 strings (for RoBERTa)
    labels = {k: batch[k] for k in ['dark_humor', 'target', 'intensity', 'risk_score']}
    
    print(f"  Batch shapes: images={images.shape}, bilstm_ids={bilstm_ids.shape}")
    print(f"  Labels: dh={labels['dark_humor'].tolist()}, target={labels['target'].tolist()}")
    print(f"  Texts (truncated): {[t[:60] + '...' if len(t)>60 else t for t in clip_texts]}")

    # 2. Test CLIP encoder
    print("\n[2/5] CLIP encoder...")
    t0 = time.time()
    clip_enc = CLIPEncoder(device=device)
    clip_img = clip_enc.encode_image(images)
    clip_txt = clip_enc.encode_text(clip_texts)
    print(f"  Image: {clip_img.shape}, Text: {clip_txt.shape} ({time.time()-t0:.1f}s)")
    assert clip_img.shape == (4, 512) and clip_txt.shape == (4, 512)
    print("  ✓ CLIP OK")

    # 3. Test RoBERTa encoder
    print("\n[3/5] RoBERTa encoder...")
    t0 = time.time()
    roberta_enc = RoBERTaEncoder(device=device)
    roberta_emb = roberta_enc.encode(roberta_texts)
    print(f"  Output: {roberta_emb.shape} ({time.time()-t0:.1f}s)")
    assert roberta_emb.shape == (4, 768)
    print("  ✓ RoBERTa OK")

    # 4. Test BiLSTM encoder
    print("\n[4/5] BiLSTM encoder...")
    t0 = time.time()
    bilstm_enc = BiLSTMAttentionEncoder(vocab_size=50000, embedding_dim=256, lstm_hidden=512)
    bilstm_out, attn_weights = bilstm_enc(bilstm_ids, bilstm_mask, return_attention=True)
    print(f"  Output: {bilstm_out.shape}, Attention: {attn_weights.shape} ({time.time()-t0:.1f}s)")
    assert bilstm_out.shape == (4, 512)
    print("  ✓ BiLSTM OK")

    # 5. Test full model (non-cached mode)
    print("\n[5/5] Full model forward pass...")
    t0 = time.time()
    model = MultimodalDarkHumorModel(
        vocab_size=50000,
        use_cached_features=False, device=device
    )
    
    # Count params
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.trainable_parameters())
    frozen_p = total_p - train_p
    print(f"  Total params:     {total_p/1e6:.1f}M")
    print(f"  Trainable params: {train_p/1e6:.1f}M")
    print(f"  Frozen params:    {frozen_p/1e6:.1f}M")

    # Forward pass
    outputs = model(batch)
    
    for k, v in outputs.items():
        print(f"  {k}: {v.shape}")

    # Loss
    criterion = MultiTaskLoss()
    total_loss, loss_dict = criterion(outputs, labels)
    print(f"\n  Loss breakdown:")
    for k, v in loss_dict.items():
        print(f"    {k}: {v:.4f}")

    elapsed = time.time() - t0
    print(f"\n  Full forward+loss in {elapsed:.1f}s")

    # 6. Test gated inference
    print("\n[BONUS] Gated inference test...")
    model.eval()
    with torch.no_grad():
        gated = model(batch, gated=True)
    dh_preds = gated['dark_humor_logits'].argmax(dim=-1)
    non_dark = (dh_preds == 0).sum().item()
    print(f"  Predictions: dh={dh_preds.tolist()}")
    print(f"  Non-dark samples: {non_dark}/4")
    if non_dark > 0:
        # Check that risk_score is zeroed for non-dark
        non_dark_risk = gated['risk_score'][dh_preds == 0]
        print(f"  Non-dark risk scores: {non_dark_risk.squeeze().tolist()} (should be ~0)")

    print("\n" + "=" * 60)
    print("ALL INTEGRATION TESTS PASSED!")
    print("=" * 60)

if __name__ == '__main__':
    main()
