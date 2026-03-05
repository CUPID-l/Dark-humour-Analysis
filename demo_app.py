"""
Phase 4 — Streamlit Multimodal Dark Humor Detector & Mental State Analyzer
============================================================================
Interactive demo that takes a meme image, extracts text via OCR,
runs it through the full 4-branch multimodal model, and displays:
  - Dark humor detection (binary)
  - Target category (7-class, gated)
  - Intensity level (4-class, gated)
  - Risk score (regression, gated)
  - Mental state analysis interpretation
  - BiLSTM attention heatmap over OCR words

Runs on CPU — frozen encoders loaded on demand.

Usage:
    streamlit run demo_app.py

Requirements:
    pip install streamlit torch torchvision transformers pillow rapidocr-onnxruntime
    (+ clip or open_clip_torch)
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

warnings.filterwarnings("ignore")

# Add project root to path
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from multimodal.tokenizer import MemeTokenizer, VOCAB_FILE
from multimodal.models.bilstm_encoder import BiLSTMAttentionEncoder
from multimodal.models.fusion import FusionMLP, TaskHead

# ─── Constants ───────────────────────────────────────────────────────────────

TARGET_NAMES = {
    0: "Racist", 1: "Sexist", 2: "Normal", 3: "Mental Health",
    4: "Violence/Death", 5: "Political/Religious", 6: "Disability"
}

INTENSITY_NAMES = {0: "None", 1: "Mild", 2: "Moderate", 3: "High/Severe"}

RISK_LEVELS = [
    (0.0, 0.2, "Very Low", "#2ECC71"),
    (0.2, 0.4, "Low", "#82E0AA"),
    (0.4, 0.6, "Moderate", "#F4D03F"),
    (0.6, 0.8, "High", "#E67E22"),
    (0.8, 1.0, "Very High", "#E74C3C"),
]

MENTAL_STATE_DESCRIPTIONS = {
    "Racist": {
        "impact": "Normalizes racial stereotypes and prejudice through humor",
        "psychological_effect": "Desensitization to racial discrimination; reinforces implicit bias",
        "vulnerable_groups": "Racial and ethnic minorities",
    },
    "Sexist": {
        "impact": "Trivializes gender-based discrimination and objectification",
        "psychological_effect": "Reinforces harmful gender norms; normalizes misogyny/misandry",
        "vulnerable_groups": "Women and gender minorities",
    },
    "Normal": {
        "impact": "General edgy humor without targeting specific group",
        "psychological_effect": "May push boundaries of acceptable humor",
        "vulnerable_groups": "General audience",
    },
    "Mental Health": {
        "impact": "Makes light of psychological disorders, self-harm, or suicide",
        "psychological_effect": "Stigmatizes mental illness; may trigger those with conditions",
        "vulnerable_groups": "People with mental health conditions",
    },
    "Violence/Death": {
        "impact": "Normalizes violence, death, or physical harm as comedic",
        "psychological_effect": "Desensitization to violence; may cause distress",
        "vulnerable_groups": "Trauma survivors, children",
    },
    "Political/Religious": {
        "impact": "Mocks political beliefs or religious practices",
        "psychological_effect": "Polarization; marginalization of faith communities",
        "vulnerable_groups": "Religious minorities, politically marginalized groups",
    },
    "Disability": {
        "impact": "Uses disability as punchline or source of ridicule",
        "psychological_effect": "Reinforces ableism; dehumanizes disabled individuals",
        "vulnerable_groups": "People with disabilities",
    },
}

MODEL_PATH = BASE / "RESULTS" / "best_model.pt"
ROBERTA_PATH = BASE / "model_output" / "final_model"
VOCAB_PATH = BASE / "data" / "vocab" / "vocab.json"


# ─── Model Loading ───────────────────────────────────────────────────────────

class DemoModel:
    """Lightweight inference wrapper — loads trainable parts + frozen encoders."""
    
    def __init__(self, device="cpu"):
        self.device = device
        self.model_loaded = False
        self.clip_model = None
        self.clip_preprocess = None
        self.roberta_tokenizer = None
        self.roberta_model = None
        self.tokenizer = None
        
        # Trainable components (loaded from checkpoint)
        self.bilstm = None
        self.fusion = None
        self.dark_humor_head = None
        self.target_head = None
        self.intensity_head = None
        self.risk_head = None
    
    def load(self):
        """Load all model components."""
        if self.model_loaded:
            return True
        
        try:
            # 1. Load custom tokenizer
            if VOCAB_PATH.exists():
                with open(VOCAB_PATH, "r", encoding="utf-8") as f:
                    vocab = json.load(f)
                self.tokenizer = MemeTokenizer(vocab=vocab, max_length=128)
            else:
                st.error(f"Vocab not found at {VOCAB_PATH}")
                return False
            
            # 2. Load CLIP
            try:
                import clip
                self.clip_model, self.clip_preprocess = clip.load(
                    "ViT-B/32", device=self.device, jit=False
                )
                self.clip_model.eval()
                self._clip_type = "openai"
            except ImportError:
                try:
                    import open_clip
                    self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                        "ViT-B-32", pretrained="openai"
                    )
                    self.clip_model = self.clip_model.to(self.device).eval()
                    self._clip_type = "open_clip"
                except ImportError:
                    st.error("Neither `clip` nor `open_clip_torch` installed.")
                    return False
            
            # 3. Load DistilRoBERTa
            from transformers import AutoTokenizer, AutoModel
            roberta_path = str(ROBERTA_PATH) if ROBERTA_PATH.exists() else "distilroberta-base"
            self.roberta_tokenizer = AutoTokenizer.from_pretrained(roberta_path)
            self.roberta_model = AutoModel.from_pretrained(roberta_path).to(self.device).eval()
            
            # 4. Build trainable components
            self.bilstm = BiLSTMAttentionEncoder(
                vocab_size=50000, embedding_dim=256, lstm_hidden=512,
                lstm_layers=3, num_heads=4, dropout=0.0  # no dropout at inference
            ).to(self.device)
            
            self.fusion = FusionMLP(
                input_dim=2304, hidden_dim=1024, output_dim=512, dropout=0.0
            ).to(self.device)
            
            self.dark_humor_head = TaskHead(512, 128, 2).to(self.device)
            self.target_head = TaskHead(512, 256, 7).to(self.device)
            self.intensity_head = TaskHead(512, 128, 4).to(self.device)
            self.risk_head = TaskHead(512, 128, 1).to(self.device)
            
            # 5. Load trained weights
            if MODEL_PATH.exists():
                checkpoint = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)
                state = checkpoint if not isinstance(checkpoint, dict) else checkpoint.get("model_state_dict", checkpoint)
                
                # Map state dict keys to components
                bilstm_state = {k.replace("bilstm_encoder.", ""): v for k, v in state.items() if k.startswith("bilstm_encoder.")}
                fusion_state = {k.replace("fusion.", ""): v for k, v in state.items() if k.startswith("fusion.")}
                dh_state = {k.replace("dark_humor_head.", ""): v for k, v in state.items() if k.startswith("dark_humor_head.")}
                tgt_state = {k.replace("target_head.", ""): v for k, v in state.items() if k.startswith("target_head.")}
                int_state = {k.replace("intensity_head.", ""): v for k, v in state.items() if k.startswith("intensity_head.")}
                risk_state = {k.replace("risk_head.", ""): v for k, v in state.items() if k.startswith("risk_head.")}
                
                if bilstm_state:
                    self.bilstm.load_state_dict(bilstm_state, strict=False)
                if fusion_state:
                    self.fusion.load_state_dict(fusion_state, strict=False)
                if dh_state:
                    self.dark_humor_head.load_state_dict(dh_state, strict=False)
                if tgt_state:
                    self.target_head.load_state_dict(tgt_state, strict=False)
                if int_state:
                    self.intensity_head.load_state_dict(int_state, strict=False)
                if risk_state:
                    self.risk_head.load_state_dict(risk_state, strict=False)
            else:
                st.warning(f"Model checkpoint not found at {MODEL_PATH}. Using random weights.")
            
            # Set eval mode
            self.bilstm.eval()
            self.fusion.eval()
            self.dark_humor_head.eval()
            self.target_head.eval()
            self.intensity_head.eval()
            self.risk_head.eval()
            
            self.model_loaded = True
            return True
            
        except Exception as e:
            st.error(f"Model loading failed: {e}")
            import traceback
            st.code(traceback.format_exc())
            return False
    
    @torch.no_grad()
    def predict(self, image: Image.Image, ocr_text: str):
        """
        Run full inference pipeline.
        
        Returns dict with predictions + attention weights.
        """
        if not self.model_loaded:
            if not self.load():
                return None
        
        # 1. CLIP image encoding
        img_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        clip_img_emb = self.clip_model.encode_image(img_input).float()  # (1, 512)
        clip_img_emb = clip_img_emb / clip_img_emb.norm(dim=-1, keepdim=True)  # L2-normalize (matches training)
        
        # 2. CLIP text encoding
        text_for_clip = ocr_text if ocr_text.strip() else "empty meme"
        if self._clip_type == "openai":
            import clip
            clip_tokens = clip.tokenize([text_for_clip], truncate=True).to(self.device)
        else:
            import open_clip
            clip_tokens = open_clip.tokenize([text_for_clip]).to(self.device)
        clip_txt_emb = self.clip_model.encode_text(clip_tokens).float()  # (1, 512)
        clip_txt_emb = clip_txt_emb / clip_txt_emb.norm(dim=-1, keepdim=True)  # L2-normalize (matches training)
        
        # 3. RoBERTa encoding
        roberta_input = self.roberta_tokenizer(
            text_for_clip, return_tensors="pt", truncation=True, 
            max_length=128, padding="max_length"
        ).to(self.device)
        roberta_out = self.roberta_model(**roberta_input)
        roberta_emb = roberta_out.last_hidden_state[:, 0, :]  # CLS token (1, 768)
        
        # 4. BiLSTM encoding (with attention weights)
        # encode() returns a plain list[int] (token IDs with BOS/EOS/PAD)
        encoded_ids = self.tokenizer.encode(ocr_text if ocr_text.strip() else "<UNK>")
        ids_tensor = torch.tensor([encoded_ids], dtype=torch.long).to(self.device)
        # Build attention mask: 1 for real tokens, 0 for PAD (id=0)
        mask_tensor = (ids_tensor != 0).long()
        
        bilstm_emb, attn_weights = self.bilstm(ids_tensor, mask_tensor, return_attention=True)
        # bilstm_emb: (1, 512), attn_weights: (1, num_heads, T, T)
        
        # 5. Fusion
        fused_input = torch.cat([clip_img_emb, clip_txt_emb, roberta_emb, bilstm_emb], dim=-1)
        fused = self.fusion(fused_input)  # (1, 512)
        
        # 6. Task heads
        dh_logits = self.dark_humor_head(fused)  # (1, 2)
        dh_probs = F.softmax(dh_logits, dim=-1)[0]  # (2,)
        dh_pred = dh_probs.argmax().item()
        dh_conf = dh_probs[dh_pred].item()
        
        result = {
            "dark_humor": {
                "prediction": "Dark Humor" if dh_pred == 1 else "Clean",
                "is_dark": dh_pred == 1,
                "confidence": dh_conf,
                "prob_clean": dh_probs[0].item(),
                "prob_dark": dh_probs[1].item(),
            }
        }
        
        # Gated outputs (only if dark humor detected)
        if dh_pred == 1:
            # Target
            tgt_logits = self.target_head(fused)
            tgt_probs = F.softmax(tgt_logits, dim=-1)[0]
            tgt_pred = tgt_probs.argmax().item()
            
            # Intensity
            int_logits = self.intensity_head(fused)
            int_probs = F.softmax(int_logits, dim=-1)[0]
            int_pred = int_probs.argmax().item()
            
            # Risk
            risk_score = torch.sigmoid(self.risk_head(fused)).item()
            
            result["target"] = {
                "prediction": TARGET_NAMES[tgt_pred],
                "confidence": tgt_probs[tgt_pred].item(),
                "all_probs": {TARGET_NAMES[i]: tgt_probs[i].item() for i in range(7)},
            }
            result["intensity"] = {
                "prediction": INTENSITY_NAMES[int_pred],
                "level": int_pred,
                "confidence": int_probs[int_pred].item(),
                "all_probs": {INTENSITY_NAMES[i]: int_probs[i].item() for i in range(4)},
            }
            result["risk"] = {
                "score": risk_score,
                "level": next(name for lo, hi, name, _ in RISK_LEVELS if lo <= risk_score < hi + 0.001),
                "color": next(color for lo, hi, _, color in RISK_LEVELS if lo <= risk_score < hi + 0.001),
            }
            result["mental_state"] = MENTAL_STATE_DESCRIPTIONS.get(
                TARGET_NAMES[tgt_pred], MENTAL_STATE_DESCRIPTIONS["Normal"]
            )
        
        # Attention visualization data
        # Average attention across heads, take query-to-key attention for each position
        # attn_weights: (1, num_heads, T, T) → average over heads → (T, T) → mean over queries → (T,)
        avg_attn = attn_weights[0].mean(dim=0)  # (T, T)
        token_importance = avg_attn.mean(dim=0)  # (T,) — how much each token is attended to
        
        # Get actual tokens (decode IDs back to words)
        seq_len = mask_tensor[0].sum().item()
        token_ids = ids_tensor[0][:seq_len].cpu().tolist()
        tokens = [self.tokenizer.id2token.get(tid, "<UNK>") for tid in token_ids]
        importance = token_importance[:seq_len].cpu().numpy()
        
        # Normalize importance to [0, 1]
        if importance.max() > importance.min():
            importance = (importance - importance.min()) / (importance.max() - importance.min())
        
        result["attention"] = {
            "tokens": tokens,
            "importance": importance.tolist(),
        }
        
        return result


# ─── OCR ─────────────────────────────────────────────────────────────────────

def extract_text_ocr(image: Image.Image) -> str:
    """Extract text from image using RapidOCR (fast, CPU-friendly)."""
    try:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()
        img_array = np.array(image.convert("RGB"))
        result, _ = engine(img_array)
        if result:
            return " ".join([line[1] for line in result])
        st.info("RapidOCR detected no text in this image. You can enter text manually below.")
        return ""
    except ImportError:
        pass
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        img_array = np.array(image.convert("RGB"))
        results = reader.readtext(img_array)
        if results:
            return " ".join([r[1] for r in results])
        st.info("EasyOCR detected no text in this image. You can enter text manually below.")
        return ""
    except ImportError:
        pass
    st.warning("No OCR library available. Install: `pip install rapidocr-onnxruntime`")
    return ""


# ─── Streamlit UI ────────────────────────────────────────────────────────────

def render_attention_heatmap(tokens, importance):
    """Render attention heatmap as colored HTML spans."""
    import html as _html
    html_parts = []
    for token, imp in zip(tokens, importance):
        if token in {"<PAD>", "<BOS>", "<EOS>"}:
            continue
        # Show unknown tokens clearly instead of raw <UNK> (which HTML eats)
        display = "[unknown]" if token == "<UNK>" else _html.escape(token)
        # Red intensity based on importance
        r = int(220 * imp + 35)
        g = int(220 * (1 - imp) + 35)
        b = 60
        bg_color = f"rgb({r},{g},{b})"
        text_color = "white" if imp > 0.5 else "black"
        html_parts.append(
            f'<span style="background-color:{bg_color}; color:{text_color}; '
            f'padding:3px 6px; margin:2px; border-radius:4px; display:inline-block; '
            f'font-family:monospace; font-size:14px;" '
            f'title="Attention: {imp:.3f}">{display}</span>'
        )
    return " ".join(html_parts)


def main():
    st.set_page_config(
        page_title="Dark Humor Detector — Multimodal Analysis",
        page_icon="🔍",
        layout="wide",
    )

    # CSS
    st.markdown("""
    <style>
        .main-header {
            text-align: center; padding: 1rem 0; 
            border-bottom: 2px solid #E0E0E0; margin-bottom: 2rem;
        }
        .result-card {
            padding: 1.2rem; border-radius: 10px; margin: 0.5rem 0;
            border-left: 5px solid; box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .metric-value { font-size: 2rem; font-weight: bold; }
        .risk-bar {
            height: 24px; border-radius: 12px; background: linear-gradient(90deg, 
            #2ECC71, #82E0AA, #F4D03F, #E67E22, #E74C3C);
            position: relative; margin: 10px 0;
        }
        .risk-marker {
            position: absolute; top: -4px; width: 6px; height: 32px;
            background: black; border-radius: 3px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Multimodal Dark Humor Detection & Mental State Analysis</h1>
        <p style="color: #666; font-size: 1.1rem;">
            4-Branch Architecture: CLIP Image + CLIP Text + DistilRoBERTa + BiLSTM (from scratch)
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.title("📋 Model Info")
        st.markdown("""
        **Architecture:**
        - CLIP ViT-B/32 (image + text) — *frozen*
        - DistilRoBERTa (humor-tuned) — *frozen*
        - BiLSTM+Attention — *from scratch*
        - Fusion MLP (2304→512) — *trained*
        
        **Task Heads:**
        - Dark Humor: Binary (Clean/Dark)
        - Target: 7 categories (gated)
        - Intensity: 4 levels (gated)
        - Risk Score: Continuous (gated)
        
        **Parameters:**
        - Total: 269.9M
        - Trainable: 36.5M
        - Frozen: 233.4M
        
        **Dataset:**
        - 144,076 memes from 5 sources
        - Train: 126,535 | Val: 6,281 | Test: 11,260
        """)
        
        st.markdown("---")
        st.markdown("**Test Results:**")
        st.metric("DH F1 Score", "65.6%")
        st.metric("Target Accuracy", "80.6%")
        st.metric("Intensity Accuracy", "65.4%")

    # Main content
    col_upload, col_text = st.columns([1, 1])
    
    with col_upload:
        st.subheader("📷 Upload Meme Image")
        uploaded_file = st.file_uploader(
            "Choose a meme image...", type=["jpg", "jpeg", "png", "gif", "webp"]
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Meme", use_container_width=True)
    
    with col_text:
        st.subheader("📝 Text Input")
        
        if uploaded_file:
            # Run OCR and store in session state so it persists across reruns
            if "last_uploaded_name" not in st.session_state or st.session_state["last_uploaded_name"] != uploaded_file.name:
                with st.spinner("Extracting text from image (OCR)..."):
                    ocr_text = extract_text_ocr(image)
                st.session_state["detected_ocr_text"] = ocr_text
                st.session_state["last_uploaded_name"] = uploaded_file.name
            
            detected = st.session_state.get("detected_ocr_text", "")
            st.text_area("Detected OCR Text (editable):", value=detected, 
                        height=100, key="ocr_display", disabled=True)
            if detected:
                st.caption(f"✅ OCR extracted {len(detected.split())} words")
            else:
                st.caption("⚠️ No text detected — enter text manually below")
        else:
            st.text_area("Or enter meme text directly:", value="", 
                        height=100, key="ocr_display",
                        placeholder="Type or paste meme text here...", disabled=True)
        
        manual_text = st.text_area(
            "Enter / override meme text:", value="",
            height=80, key="manual_override",
            placeholder="Leave empty to use OCR text above, or type here to override"
        )

    # Analyze button
    st.markdown("---")
    
    if uploaded_file:
        if st.button("🔍 Analyze Meme", type="primary", use_container_width=True):
            # Use manual text if provided, otherwise fall back to OCR
            final_text = manual_text.strip() if manual_text.strip() else st.session_state.get("detected_ocr_text", "")
            
            if not final_text.strip():
                st.warning("⚠️ No text detected or entered. The model relies heavily on text — results may be unreliable. Try entering text manually above.")
            
            with st.spinner("Loading model and running inference..."):
                model = get_model()
                if model is None:
                    st.error("Failed to load model.")
                    return
                
                result = model.predict(image, final_text)
            
            if result is None:
                st.error("Prediction failed.")
                return
            
            render_results(result, final_text)
            
            # Debug info
            with st.expander("🔍 Debug: Input used for prediction"):
                st.text(f"Text fed to model: {final_text[:200] if final_text else '(empty)'}")
                st.text(f"Text source: {'Manual override' if manual_text.strip() else 'OCR'}")
                st.text(f"Image size: {image.size}")
    else:
        st.info("👆 Upload a meme image to begin analysis.")
        
        # Text-only demo mode
        st.markdown("---")
        st.subheader("📝 Text-Only Demo Mode")
        demo_text = st.text_input(
            "Enter text to analyze (without image):",
            placeholder="When you realize Monday is tomorrow...",
        )
        if demo_text and st.button("🔍 Analyze Text", use_container_width=True):
            # Create a blank image for CLIP (512x512 black)
            dummy_image = Image.new("RGB", (512, 512), (128, 128, 128))
            
            with st.spinner("Analyzing..."):
                model = get_model()
                if model is None:
                    st.error("Failed to load model.")
                    return
                result = model.predict(dummy_image, demo_text)
            
            if result:
                st.warning("⚠️ Text-only mode — image features use a blank placeholder. Results may differ from actual meme analysis.")
                render_results(result, demo_text)


@st.cache_resource
def get_model():
    """Load model once and cache."""
    model = DemoModel(device="cpu")
    success = model.load()
    return model if success else None


def render_results(result, text):
    """Render all prediction results."""
    dh = result["dark_humor"]
    
    # Main detection result
    st.markdown("---")
    st.subheader("📊 Analysis Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        color = "#E74C3C" if dh["is_dark"] else "#2ECC71"
        st.markdown(f"""
        <div class="result-card" style="border-color: {color}; background: {color}11;">
            <h3 style="margin:0;">Dark Humor Detection</h3>
            <div class="metric-value" style="color: {color};">{dh['prediction']}</div>
            <p>Confidence: <b>{dh['confidence']*100:.1f}%</b></p>
            <p style="font-size: 0.85rem; color: #666;">
                P(Clean) = {dh['prob_clean']*100:.1f}% | P(Dark) = {dh['prob_dark']*100:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    if dh["is_dark"] and "target" in result:
        tgt = result["target"]
        intensity = result["intensity"]
        risk = result["risk"]
        
        with col2:
            st.markdown(f"""
            <div class="result-card" style="border-color: #E67E22; background: #E67E2211;">
                <h3 style="margin:0;">Target Category</h3>
                <div class="metric-value" style="color: #E67E22;">{tgt['prediction']}</div>
                <p>Confidence: <b>{tgt['confidence']*100:.1f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            int_colors = {0: "#2ECC71", 1: "#F4D03F", 2: "#E67E22", 3: "#E74C3C"}
            int_color = int_colors.get(intensity["level"], "#666")
            st.markdown(f"""
            <div class="result-card" style="border-color: {int_color}; background: {int_color}11;">
                <h3 style="margin:0;">Intensity</h3>
                <div class="metric-value" style="color: {int_color};">{intensity['prediction']}</div>
                <p>Confidence: <b>{intensity['confidence']*100:.1f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
        
        # Risk score bar
        st.markdown("#### 🎯 Risk Score")
        risk_pct = risk["score"] * 100
        st.markdown(f"""
        <div style="position:relative; margin: 10px 0 30px 0;">
            <div class="risk-bar"></div>
            <div class="risk-marker" style="left: {risk_pct}%;"></div>
            <div style="text-align:center; margin-top:5px;">
                <span style="font-size:1.5rem; font-weight:bold; color:{risk['color']};">
                    {risk['score']:.3f} — {risk['level']} Risk
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Target probability distribution
        st.markdown("#### 📊 Target Category Probabilities")
        tgt_probs = tgt["all_probs"]
        sorted_tgt = sorted(tgt_probs.items(), key=lambda x: x[1], reverse=True)
        for name, prob in sorted_tgt:
            bar_width = prob * 100
            is_pred = name == tgt["prediction"]
            weight = "bold" if is_pred else "normal"
            indicator = " ◄" if is_pred else ""
            st.markdown(f"""
            <div style="display:flex; align-items:center; margin:3px 0;">
                <span style="width:150px; font-weight:{weight}; font-size:0.9rem;">{name}{indicator}</span>
                <div style="flex:1; background:#E0E0E0; border-radius:4px; height:20px; margin:0 8px;">
                    <div style="width:{bar_width}%; background:#E67E22; height:100%; border-radius:4px;"></div>
                </div>
                <span style="width:50px; text-align:right; font-weight:{weight};">{prob*100:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)
        
        # Mental state analysis
        st.markdown("---")
        st.subheader("🧠 Mental State Analysis")
        ms = result.get("mental_state", {})
        col_ms1, col_ms2 = st.columns(2)
        with col_ms1:
            st.markdown(f"""
            **Psychological Impact:**  
            {ms.get('impact', 'N/A')}
            
            **Effect on Viewers:**  
            {ms.get('psychological_effect', 'N/A')}
            """)
        with col_ms2:
            st.markdown(f"""
            **Vulnerable Groups:**  
            {ms.get('vulnerable_groups', 'N/A')}
            
            **Overall Assessment:**  
            Target: **{tgt['prediction']}** | Intensity: **{intensity['prediction']}** | Risk: **{risk['level']}**
            """)
    
    else:
        with col2:
            st.markdown("""
            <div class="result-card" style="border-color: #2ECC71; background: #2ECC7111;">
                <h3>No Dark Humor Detected</h3>
                <p>Target, intensity, and risk analysis are only performed when dark humor is detected (gated inference).</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Attention Visualization
    if "attention" in result and result["attention"]["tokens"]:
        st.markdown("---")
        st.subheader("🔬 BiLSTM Attention Visualization")
        st.markdown("""
        <p style="color:#666; font-size:0.9rem;">
        Word importance from the custom BiLSTM+Attention encoder (built from scratch).
        <span style="background:rgb(255,35,60); color:white; padding:2px 6px; border-radius:3px;">High attention</span>
        <span style="background:rgb(35,255,60); color:black; padding:2px 6px; border-radius:3px;">Low attention</span>
        </p>
        """, unsafe_allow_html=True)
        
        attn = result["attention"]
        html = render_attention_heatmap(attn["tokens"], attn["importance"])
        st.markdown(f'<div style="line-height:2.2; padding:10px; background:#FAFAFA; border-radius:8px;">{html}</div>',
                    unsafe_allow_html=True)


if __name__ == "__main__":
    main()
