"""
utils/text_utils.py
-------------------
Arabic text normalisation for ASR transcript post-processing.
Applied to BOTH reference and hypothesis before WER/CER scoring
to avoid penalising orthographic variants that are not real errors.
"""

import re
import unicodedata
from typing import List


# ─────────────────────────────────────────────
# Arabic character vocabulary  (for CNN-LSTM CTC)
# ─────────────────────────────────────────────
ARABIC_CHARS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهويءأإآة ")
BLANK_TOKEN  = "<blank>"
UNK_TOKEN    = "<unk>"

# Build vocab: blank at index 0 (required by CTC), then chars, then unk
VOCAB       = [BLANK_TOKEN] + ARABIC_CHARS + [UNK_TOKEN]
VOCAB_SIZE  = len(VOCAB)                     # ~39 tokens
CHAR2IDX    = {c: i for i, c in enumerate(VOCAB)}
IDX2CHAR    = {i: c for c, i in CHAR2IDX.items()}


# ─────────────────────────────────────────────
# Text normalisation
# ─────────────────────────────────────────────
def normalize_arabic(text: str, remove_diacritics: bool = True) -> str:
    """
    Canonicalise Arabic text for WER/CER evaluation.

    Steps applied:
      1. Remove diacritics (tashkeel / harakat)
      2. Normalise alef variants → bare alef  (أإآٱ → ا)
      3. Normalise teh marbuta → heh  (ة → ه)  — common eval convention
      4. Normalise yeh variants  (ى → ي)
      5. Remove tatweel / kashida  (ـ)
      6. Keep only Arabic letters + space; strip punctuation & numerals
      7. Collapse whitespace
    """
    # 1. Remove diacritics
    if remove_diacritics:
        text = re.sub(r'[\u064B-\u065F\u0670\u0674]', '', text)

    # 2. Normalise alef variants
    text = re.sub(r'[أإآٱ]', 'ا', text)

    # 3. Normalise teh marbuta
    text = text.replace('ة', 'ه')

    # 4. Normalise yeh variants
    text = re.sub(r'[ىئ]', 'ي', text)

    # 5. Remove tatweel
    text = text.replace('\u0640', '')

    # 6. Keep Arabic letters and space only
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)

    # 7. Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def text_to_ids(text: str) -> List[int]:
    """Convert normalised Arabic text to list of vocabulary indices."""
    text = normalize_arabic(text)
    return [CHAR2IDX.get(c, CHAR2IDX[UNK_TOKEN]) for c in text]


def ids_to_text(ids: List[int], remove_blank: bool = True) -> str:
    """Convert CTC output indices back to string, collapsing repeats."""
    chars = []
    prev  = None
    for idx in ids:
        if idx == prev:           # CTC collapse repeated tokens
            prev = idx
            continue
        prev = idx
        char = IDX2CHAR.get(idx, '')
        if remove_blank and char == BLANK_TOKEN:
            continue
        chars.append(char)
    return ''.join(chars).strip()


def greedy_ctc_decode(log_probs: "torch.Tensor") -> str:
    """
    Greedy CTC decoding from log-probability tensor [T, vocab_size].
    Returns decoded Arabic string.
    """
    indices = log_probs.argmax(dim=-1).tolist()
    return ids_to_text(indices)