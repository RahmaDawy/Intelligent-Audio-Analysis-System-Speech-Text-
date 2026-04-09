"""
evaluation/metrics.py
---------------------
WER, CER, and full evaluation suite for both ASR models.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Tuple, Dict
from jiwer import wer, cer, process_words, process_characters
from utils.text_utils import normalize_arabic


def compute_wer_cer(
    references: List[str],
    hypotheses: List[str],
    normalize: bool = True,
) -> Tuple[float, float]:
    """
    Compute Word Error Rate and Character Error Rate.

    WER = (S + D + I) / N
      S = substitutions, D = deletions, I = insertions, N = reference words

    CER = same formula but at character level.
    Critical for Arabic due to morphological complexity.

    Args:
        references  : list of ground-truth Arabic strings
        hypotheses  : list of model output strings
        normalize   : apply Arabic text normalisation before scoring

    Returns:
        (wer_score, cer_score) as floats in [0, 1]
    """
    if normalize:
        references = [normalize_arabic(r) for r in references]
        hypotheses = [normalize_arabic(h) for h in hypotheses]

    # Filter empty references
    pairs = [(r, h) for r, h in zip(references, hypotheses) if len(r) > 0]
    if not pairs:
        return 0.0, 0.0
    refs, hyps = zip(*pairs)

    wer_score = wer(list(refs), list(hyps))
    cer_score = cer(list(refs), list(hyps))

    return float(wer_score), float(cer_score)


def detailed_evaluation(
    references: List[str],
    hypotheses: List[str],
    normalize: bool = True,
) -> Dict:
    """
    Full evaluation report with error breakdown.

    Returns a dict with:
      wer, cer,
      substitutions, deletions, insertions,
      total_reference_words, total_reference_chars,
      num_samples, num_correct_sentences
    """
    if normalize:
        references = [normalize_arabic(r) for r in references]
        hypotheses = [normalize_arabic(h) for h in hypotheses]

    pairs = [(r, h) for r, h in zip(references, hypotheses) if len(r) > 0]
    if not pairs:
        return {}
    refs, hyps = zip(*pairs)
    refs, hyps = list(refs), list(hyps)

    word_out = process_words(refs, hyps)
    char_out = process_characters(refs, hyps)

    wer_val = word_out.wer
    cer_val = char_out.cer

    total_words = sum(len(r.split()) for r in refs)
    total_chars = sum(len(r) for r in refs)

    num_correct = sum(1 for r, h in zip(refs, hyps) if r.strip() == h.strip())

    return {
        "wer"                   : round(wer_val, 4),
        "cer"                   : round(cer_val, 4),
        "word_substitutions"    : word_out.substitutions,
        "word_deletions"        : word_out.deletions,
        "word_insertions"       : word_out.insertions,
        "char_substitutions"    : char_out.substitutions,
        "char_deletions"        : char_out.deletions,
        "char_insertions"       : char_out.insertions,
        "total_reference_words" : total_words,
        "total_reference_chars" : total_chars,
        "num_samples"           : len(refs),
        "num_correct_sentences" : num_correct,
        "sentence_accuracy"     : round(num_correct / max(len(refs), 1), 4),
    }


def print_evaluation_report(model_name: str, refs: List[str], hyps: List[str]):
    """Pretty-print a full evaluation report."""
    metrics = detailed_evaluation(refs, hyps)
    if not metrics:
        print("No valid samples to evaluate.")
        return

    print(f"\n{'═'*55}")
    print(f"  Evaluation Report — {model_name}")
    print(f"{'═'*55}")
    print(f"  Samples         : {metrics['num_samples']:,}")
    print(f"  WER             : {metrics['wer']*100:.2f}%")
    print(f"  CER             : {metrics['cer']*100:.2f}%")
    print(f"  Sentence Accuracy: {metrics['sentence_accuracy']*100:.2f}%")
    print(f"─{'─'*54}")
    print(f"  Word errors     : S={metrics['word_substitutions']} "
          f"D={metrics['word_deletions']} I={metrics['word_insertions']}")
    print(f"  Char errors     : S={metrics['char_substitutions']} "
          f"D={metrics['char_deletions']} I={metrics['char_insertions']}")
    print(f"  Ref words total : {metrics['total_reference_words']:,}")
    print(f"  Ref chars total : {metrics['total_reference_chars']:,}")
    print(f"{'═'*55}\n")


def compare_models(
    refs: List[str],
    hyps_model1: List[str],
    hyps_model2: List[str],
):
    """Side-by-side comparison of both models."""
    m1 = detailed_evaluation(refs, hyps_model1)
    m2 = detailed_evaluation(refs, hyps_model2)

    print(f"\n{'═'*65}")
    print(f"  {'Metric':<28} {'Model 1 (CNN+BiLSTM)':>15} {'Model 2 (Whisper)':>15}")
    print(f"{'─'*65}")
    for k, label in [
        ("wer",                "WER"),
        ("cer",                "CER"),
        ("sentence_accuracy",  "Sentence Accuracy"),
        ("word_substitutions", "Word Substitutions"),
        ("word_deletions",     "Word Deletions"),
        ("word_insertions",    "Word Insertions"),
    ]:
        v1 = m1.get(k, 0)
        v2 = m2.get(k, 0)
        if isinstance(v1, float) and v1 <= 1.0:
            print(f"  {label:<28} {v1*100:>14.2f}% {v2*100:>14.2f}%")
        else:
            print(f"  {label:<28} {v1:>15} {v2:>15}")
    print(f"{'═'*65}\n")