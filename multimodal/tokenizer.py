"""
Phase 1, Step 1.1 — Custom Meme Text Tokenizer (Built from Scratch)
====================================================================
Word-level tokenizer designed specifically for meme OCR text:
  - Handles OCR artifacts, ALL CAPS, internet slang, emoji
  - Cleans URLs, @mentions, t.co links
  - Builds vocabulary from corpus frequency counts
  - Supports encode/decode, padding, truncation
  - Saves/loads vocab as JSON

NLP Concepts Demonstrated:
  - Corpus-driven vocabulary construction
  - Frequency-based cutoffs (min_freq, max_vocab)
  - Special token handling (PAD, UNK, BOS, EOS)
  - Text normalization pipeline
  - OOV (out-of-vocabulary) handling via <UNK>

Usage:
    # Build vocab from corpus
    python tokenizer.py --build --max-vocab 50000 --min-freq 2

    # Test tokenizer
    python tokenizer.py --test "When you realize it's Monday again"

    # Show vocab stats
    python tokenizer.py --stats
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent  # final_project/
FINAL_DIR = BASE / "data" / "final"
VOCAB_DIR = BASE / "data" / "vocab"
VOCAB_FILE = VOCAB_DIR / "vocab.json"
VOCAB_META = VOCAB_DIR / "vocab_meta.json"


# ─── Special Tokens ──────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


# ─── Text Preprocessing ──────────────────────────────────────────────────────

# Regex patterns (compiled once)
URL_PATTERN = re.compile(
    r'https?://\S+|www\.\S+|t\.co/\S+', re.IGNORECASE
)
MENTION_PATTERN = re.compile(r'@\w+')
HASHTAG_PATTERN = re.compile(r'#(\w+)')
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u200d\u2640-\u2642\u2600-\u2B55\u23cf\u23e9\u231a\ufe0f\u3030"
    "]+",
    flags=re.UNICODE,
)
REPEATED_CHARS = re.compile(r'(.)\1{2,}')  # 3+ repeated chars → 2
MULTI_SPACE = re.compile(r'\s+')
IMGFLIP_PATTERN = re.compile(r'imgflip\.com', re.IGNORECASE)
WATERMARK_PATTERNS = re.compile(
    r'(imgflip\.com|mematic|made\s+with\s+\w+|@\w+memes?|memecenter|'
    r'quickmeme|knowyourmeme|9gag|ifunny|gettyimages|shutterstock|'
    r'dreamstime|istock)',
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """
    Full text normalization pipeline for meme OCR text.
    
    Pipeline:
    1. Remove URLs (t.co links, http/https)
    2. Remove @mentions
    3. Extract hashtag words (remove #)
    4. Replace emoji with <EMOJI> token
    5. Remove watermark text (imgflip, mematic, etc.)
    6. Lowercase
    7. Collapse repeated characters (lolllll → loll)
    8. Normalize whitespace
    9. Strip
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Remove URLs
    text = URL_PATTERN.sub(" <URL> ", text)

    # 2. Remove @mentions
    text = MENTION_PATTERN.sub(" <USER> ", text)

    # 3. Hashtags → extract word
    text = HASHTAG_PATTERN.sub(r" \1 ", text)

    # 4. Replace emoji clusters with token
    text = EMOJI_PATTERN.sub(" <EMOJI> ", text)

    # 5. Remove watermarks
    text = WATERMARK_PATTERNS.sub(" ", text)

    # 6. Lowercase
    text = text.lower()

    # 7. Collapse repeated chars (e.g., "noooooo" → "noo")
    text = REPEATED_CHARS.sub(r'\1\1', text)

    # 8. Basic punctuation normalization — keep sentence-level punctuation
    # but split it from words so it becomes its own token
    text = re.sub(r'([.!?,;:\'\"()\[\]{}])', r' \1 ', text)

    # 9. Normalize whitespace
    text = MULTI_SPACE.sub(' ', text).strip()

    return text


def tokenize(text: str) -> list[str]:
    """
    Word-level tokenization after normalization.
    Simply splits on whitespace — works well for English meme text
    after our normalization pipeline has handled punctuation separation.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []
    return normalized.split()


# ─── Vocabulary Builder ──────────────────────────────────────────────────────

class MemeTokenizer:
    """
    Custom word-level tokenizer for meme OCR text.
    
    Built from scratch — no HuggingFace, no spaCy, no NLTK.
    Designed for the BiLSTM+Attention branch of our multimodal model.
    """

    def __init__(self, vocab: Optional[dict] = None, max_length: int = 128):
        """
        Args:
            vocab: token → id mapping dict. If None, must call build_vocab() first.
            max_length: Maximum sequence length for padding/truncation.
        """
        self.max_length = max_length

        if vocab is not None:
            self.token2id = vocab
            self.id2token = {v: k for k, v in vocab.items()}
            self.vocab_size = len(vocab)
        else:
            self.token2id = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
            self.id2token = {i: t for i, t in enumerate(SPECIAL_TOKENS)}
            self.vocab_size = len(SPECIAL_TOKENS)

    def build_vocab(self, texts: list[str], max_vocab: int = 50000,
                    min_freq: int = 2) -> dict:
        """
        Build vocabulary from a corpus of texts.
        
        Args:
            texts: List of raw text strings (before preprocessing).
            max_vocab: Maximum vocabulary size (including special tokens).
            min_freq: Minimum frequency for a token to be included.
            
        Returns:
            Vocabulary statistics dict.
        """
        print(f"Building vocabulary from {len(texts):,} texts...")
        print(f"  Max vocab: {max_vocab:,}, Min freq: {min_freq}")

        # Count all tokens
        counter = Counter()
        total_tokens = 0
        empty_texts = 0

        for i, text in enumerate(texts):
            tokens = tokenize(text)
            if not tokens:
                empty_texts += 1
                continue
            counter.update(tokens)
            total_tokens += len(tokens)

            if (i + 1) % 25000 == 0:
                print(f"  Processed {i+1:,} / {len(texts):,} texts "
                      f"({len(counter):,} unique tokens so far)")

        print(f"\nCorpus statistics:")
        print(f"  Total tokens:  {total_tokens:,}")
        print(f"  Unique tokens: {len(counter):,}")
        print(f"  Empty texts:   {empty_texts:,}")

        # Filter by min_freq
        filtered = {tok: freq for tok, freq in counter.items() if freq >= min_freq}
        print(f"  After min_freq={min_freq} filter: {len(filtered):,} tokens")

        # Take top (max_vocab - num_special_tokens) by frequency
        available_slots = max_vocab - len(SPECIAL_TOKENS)
        top_tokens = sorted(filtered.items(), key=lambda x: -x[1])[:available_slots]

        # Build vocabulary: special tokens first, then by frequency rank
        self.token2id = {}
        for i, tok in enumerate(SPECIAL_TOKENS):
            self.token2id[tok] = i

        for rank, (tok, freq) in enumerate(top_tokens):
            self.token2id[tok] = len(SPECIAL_TOKENS) + rank

        self.id2token = {v: k for k, v in self.token2id.items()}
        self.vocab_size = len(self.token2id)

        # Coverage analysis
        covered_tokens = sum(freq for tok, freq in counter.items() if tok in self.token2id)
        coverage = covered_tokens / total_tokens if total_tokens > 0 else 0

        # Frequency distribution
        freqs = sorted(counter.values(), reverse=True)
        stats = {
            "vocab_size": self.vocab_size,
            "max_vocab_requested": max_vocab,
            "min_freq": min_freq,
            "total_corpus_tokens": total_tokens,
            "unique_corpus_tokens": len(counter),
            "tokens_after_min_freq": len(filtered),
            "tokens_in_vocab": self.vocab_size - len(SPECIAL_TOKENS),
            "special_tokens": len(SPECIAL_TOKENS),
            "coverage_pct": round(coverage * 100, 2),
            "empty_texts": empty_texts,
            "top_50_tokens": [
                {"token": tok, "freq": freq}
                for tok, freq in top_tokens[:50]
            ],
            "freq_distribution": {
                "freq_1": sum(1 for f in freqs if f == 1),
                "freq_2_5": sum(1 for f in freqs if 2 <= f <= 5),
                "freq_6_20": sum(1 for f in freqs if 6 <= f <= 20),
                "freq_21_100": sum(1 for f in freqs if 21 <= f <= 100),
                "freq_101_1000": sum(1 for f in freqs if 101 <= f <= 1000),
                "freq_1000+": sum(1 for f in freqs if f > 1000),
            },
            "oov_tokens_excluded": len(counter) - len(filtered),
        }

        print(f"\nVocabulary built:")
        print(f"  Vocab size:    {self.vocab_size:,} "
              f"(4 special + {self.vocab_size - 4:,} learned)")
        print(f"  Token coverage: {coverage*100:.2f}% of corpus tokens")
        print(f"  OOV rate:       {(1-coverage)*100:.2f}%")

        return stats

    def encode(self, text: str, add_special: bool = True,
               padding: bool = True, truncation: bool = True) -> list[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Raw text string.
            add_special: Add BOS/EOS tokens.
            padding: Pad to max_length.
            truncation: Truncate to max_length.
            
        Returns:
            List of token IDs.
        """
        tokens = tokenize(text)

        # Convert to IDs
        ids = [self.token2id.get(tok, UNK_ID) for tok in tokens]

        # Add special tokens
        if add_special:
            ids = [BOS_ID] + ids + [EOS_ID]

        # Truncate
        if truncation and len(ids) > self.max_length:
            ids = ids[:self.max_length - 1] + [EOS_ID]  # keep EOS at end

        # Pad
        if padding:
            pad_len = self.max_length - len(ids)
            if pad_len > 0:
                ids = ids + [PAD_ID] * pad_len

        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            ids: List of token IDs.
            skip_special: Skip special tokens in output.
            
        Returns:
            Decoded text string.
        """
        tokens = []
        for idx in ids:
            tok = self.id2token.get(idx, UNK_TOKEN)
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)
        return " ".join(tokens)

    def batch_encode(self, texts: list[str], add_special: bool = True,
                     padding: bool = True, truncation: bool = True) -> list[list[int]]:
        """Encode a batch of texts."""
        return [
            self.encode(t, add_special=add_special,
                        padding=padding, truncation=truncation)
            for t in texts
        ]

    def get_attention_mask(self, ids: list[int]) -> list[int]:
        """
        Generate attention mask: 1 for real tokens, 0 for padding.
        Used by the BiLSTM to ignore padded positions.
        """
        return [0 if idx == PAD_ID else 1 for idx in ids]

    def save(self, vocab_path: Optional[Path] = None,
             meta_path: Optional[Path] = None,
             stats: Optional[dict] = None):
        """Save vocabulary and metadata to JSON files."""
        vocab_path = vocab_path or VOCAB_FILE
        meta_path = meta_path or VOCAB_META

        vocab_path.parent.mkdir(parents=True, exist_ok=True)

        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=None)

        meta = {
            "vocab_size": self.vocab_size,
            "max_length": self.max_length,
            "special_tokens": {tok: self.token2id[tok] for tok in SPECIAL_TOKENS},
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
        }
        if stats:
            meta["build_stats"] = stats

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"\nSaved vocab to {vocab_path} ({vocab_path.stat().st_size / 1024:.0f} KB)")
        print(f"Saved metadata to {meta_path}")

    @classmethod
    def load(cls, vocab_path: Optional[Path] = None,
             meta_path: Optional[Path] = None,
             max_length: int = 128) -> "MemeTokenizer":
        """Load tokenizer from saved files."""
        vocab_path = vocab_path or VOCAB_FILE
        meta_path = meta_path or VOCAB_META

        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            max_length = meta.get("max_length", max_length)

        tokenizer = cls(vocab=vocab, max_length=max_length)
        print(f"Loaded tokenizer: {tokenizer.vocab_size:,} tokens, "
              f"max_length={max_length}")
        return tokenizer


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Meme Text Tokenizer")
    parser.add_argument("--build", action="store_true",
                        help="Build vocabulary from training corpus")
    parser.add_argument("--max-vocab", type=int, default=50000,
                        help="Maximum vocabulary size (default: 50000)")
    parser.add_argument("--min-freq", type=int, default=2,
                        help="Minimum token frequency (default: 2)")
    parser.add_argument("--max-length", type=int, default=128,
                        help="Maximum sequence length (default: 128)")
    parser.add_argument("--test", type=str, default=None,
                        help="Test encoding/decoding on a given text")
    parser.add_argument("--stats", action="store_true",
                        help="Show vocabulary statistics")
    args = parser.parse_args()

    if args.build:
        # Load training texts
        train_csv = FINAL_DIR / "final_train.csv"
        print(f"Loading training data from {train_csv}...")
        df = pd.read_csv(train_csv)
        texts = df["ocr_text"].dropna().tolist()
        print(f"Loaded {len(texts):,} non-empty texts from {len(df):,} samples")

        # Build
        tokenizer = MemeTokenizer(max_length=args.max_length)
        stats = tokenizer.build_vocab(
            texts,
            max_vocab=args.max_vocab,
            min_freq=args.min_freq,
        )

        # Save
        tokenizer.save(stats=stats)

        # Quick test
        print("\n--- Quick Encoding Test ---")
        test_texts = [
            "When you realize it's Monday again",
            "NOBODY: ME AT 3AM: imgflip.com",
            "this nigga funny https://t.co/abc123",
            "சிரிப்பு வருது",  # Tamil text
        ]
        for t in test_texts:
            ids = tokenizer.encode(t)
            decoded = tokenizer.decode(ids)
            n_unk = sum(1 for i in ids if i == UNK_ID)
            n_real = sum(1 for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID))
            print(f"\n  Input:   '{t}'")
            print(f"  Tokens:  {tokenize(t)}")
            print(f"  IDs:     {ids[:20]}{'...' if len(ids) > 20 else ''}")
            print(f"  Decoded: '{decoded}'")
            print(f"  UNK:     {n_unk}/{n_real} tokens")

    elif args.test:
        tokenizer = MemeTokenizer.load(max_length=args.max_length)
        text = args.test
        ids = tokenizer.encode(text)
        mask = tokenizer.get_attention_mask(ids)
        decoded = tokenizer.decode(ids)
        tokens = tokenize(text)

        print(f"Input:    '{text}'")
        print(f"Normalized: '{normalize_text(text)}'")
        print(f"Tokens:   {tokens}")
        print(f"IDs:      {ids}")
        print(f"Mask:     {mask}")
        print(f"Decoded:  '{decoded}'")
        print(f"Length:   {sum(mask)} real + {len(ids) - sum(mask)} padding = {len(ids)}")

        # UNK analysis
        unk_tokens = [tok for tok, i in zip(tokens, ids[1:]) if i == UNK_ID]
        if unk_tokens:
            print(f"UNK tokens: {unk_tokens}")

    elif args.stats:
        if not VOCAB_META.exists():
            print("No vocab metadata found. Run --build first.")
            return 1

        with open(VOCAB_META, "r", encoding="utf-8") as f:
            meta = json.load(f)

        print("=== Vocabulary Statistics ===")
        print(f"Vocab size:      {meta['vocab_size']:,}")
        print(f"Max length:      {meta['max_length']}")
        print(f"Special tokens:  {meta['special_tokens']}")

        if "build_stats" in meta:
            bs = meta["build_stats"]
            print(f"\nCorpus tokens:   {bs['total_corpus_tokens']:,}")
            print(f"Unique tokens:   {bs['unique_corpus_tokens']:,}")
            print(f"Coverage:        {bs['coverage_pct']}%")
            print(f"OOV rate:        {100 - bs['coverage_pct']:.2f}%")
            print(f"\nFrequency distribution:")
            for k, v in bs["freq_distribution"].items():
                print(f"  {k:>15}: {v:>6,}")
            print(f"\nTop 20 tokens:")
            for i, entry in enumerate(bs["top_50_tokens"][:20], 1):
                print(f"  {i:>3}. {entry['token']:>20} — {entry['freq']:>7,}")
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
