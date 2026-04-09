"""
data/dataset.py
---------------
Mozilla Common Voice Arabic dataset pipeline.
Supports both local TSV+clips layout and HuggingFace Datasets streaming.
"""

import os
import torch
import torchaudio
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Callable, Dict, Tuple

from utils.preprocessing import (
    load_audio, bandpass_filter, vad_trim,
    rms_normalize, extract_logmel, extract_mfcc,
    augment_waveform, apply_spec_augment, TARGET_SR, MAX_DURATION_S,
)
from utils.text_utils import normalize_arabic, text_to_ids, VOCAB_SIZE


# ─────────────────────────────────────────────
# Base Dataset class (local Common Voice layout)
# ─────────────────────────────────────────────
class CommonVoiceArabic(Dataset):
    """
    Loads Mozilla Common Voice Arabic from the standard downloaded layout:
      <root>/
        validated.tsv   (or train.tsv / dev.tsv / test.tsv)
        clips/          (mp3 files)

    Args:
        root        : path to the cv-corpus-XX/ar/ folder
        split       : "train" | "dev" | "test" | "validated"
        feature     : "logmel" | "mfcc"
        augment     : apply waveform + SpecAugment during __getitem__
        max_duration: skip clips longer than this (seconds)
        min_duration: skip clips shorter than this (seconds)
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        feature: str = "logmel",
        augment: bool = False,
        max_duration: float = MAX_DURATION_S,
        min_duration: float = 0.5,
    ):
        self.root        = Path(root)
        self.clips_dir   = self.root / "clips"
        self.feature     = feature
        self.augment     = augment
        self.max_samples = int(max_duration * TARGET_SR)
        self.min_samples = int(min_duration * TARGET_SR)

        tsv_path = self.root / f"{split}.tsv"
        if not tsv_path.exists():
            # Fall back to validated.tsv
            tsv_path = self.root / "validated.tsv"

        df = pd.read_csv(tsv_path, sep='\t', usecols=['path', 'sentence'])
        df = df.dropna(subset=['sentence'])
        df['sentence'] = df['sentence'].apply(normalize_arabic)
        df = df[df['sentence'].str.len() > 0]  # drop empty after normalisation

        self.samples = df.reset_index(drop=True)
        print(f"[Dataset] '{split}' — {len(self.samples):,} samples loaded from {tsv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        row      = self.samples.iloc[idx]
        audio_path = self.clips_dir / row['path']

        if not audio_path.exists():
            return None   # collate_fn will skip None

        try:
            waveform, sr = load_audio(str(audio_path))
        except Exception:
            return None

        # Duration filter
        n_samples = waveform.shape[1]
        if n_samples < self.min_samples or n_samples > self.max_samples:
            return None

        # Preprocessing
        waveform = bandpass_filter(waveform, sr)
        waveform = vad_trim(waveform, sr)
        waveform = rms_normalize(waveform)

        # Optional augmentation (training only)
        if self.augment:
            waveform = augment_waveform(waveform, sr)

        # Feature extraction
        if self.feature == "logmel":
            features = extract_logmel(waveform)     # [1, 80, T]
        else:
            features = extract_mfcc(waveform)       # [1, 120, T]

        if self.augment:
            features = apply_spec_augment(features)

        # Label encoding
        label_ids = torch.tensor(text_to_ids(row['sentence']), dtype=torch.long)

        return {
            "features"   : features,           # [1, F, T]
            "labels"     : label_ids,           # [L]
            "transcript" : row['sentence'],
        }


# ─────────────────────────────────────────────
# Collate function — handles variable-length sequences
# ─────────────────────────────────────────────
def collate_fn(batch):
    """Pad features and labels; return lengths for CTC loss."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    # Pad features along time axis
    feat_lens  = torch.tensor([b["features"].shape[-1] for b in batch])
    label_lens = torch.tensor([len(b["labels"])        for b in batch])

    max_feat_len  = feat_lens.max().item()
    max_label_len = label_lens.max().item()
    F_dim         = batch[0]["features"].shape[1]

    padded_features = torch.zeros(len(batch), 1, F_dim, max_feat_len)
    padded_labels   = torch.zeros(len(batch), max_label_len, dtype=torch.long)

    for i, b in enumerate(batch):
        T = b["features"].shape[-1]
        padded_features[i, :, :, :T] = b["features"]
        L = len(b["labels"])
        padded_labels[i, :L]         = b["labels"]

    return {
        "features"    : padded_features,   # [B, 1, F, T]
        "labels"      : padded_labels,     # [B, L_max]
        "feat_lengths": feat_lens,         # [B]
        "label_lengths": label_lens,       # [B]
        "transcripts" : [b["transcript"] for b in batch],
    }


# ─────────────────────────────────────────────
# HuggingFace Datasets wrapper (streaming mode)
# ─────────────────────────────────="────────────
class HFCommonVoiceArabic(Dataset):
    """
    Wraps the HuggingFace mozilla-foundation/common_voice_13_0 dataset.
    Use when you don't want to download the full corpus locally.

    Example:
        ds = HFCommonVoiceArabic(split="train", streaming=False)
    """

    def __init__(
        self,
        split: str = "train",
        feature: str = "logmel",
        augment: bool = False,
        streaming: bool = True,
        cache_dir: str = ".cache/cv_arabic",
    ):
        from datasets import load_dataset
        self.feature = feature
        self.augment = augment

        self.hf_ds = load_dataset(
            "mozilla-foundation/common_voice_13_0",
            "ar",
            split=split,
            streaming=streaming,
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        print(f"[HFDataset] '{split}' stream ready.")

    def __iter__(self):
        for item in self.hf_ds:
            audio_array = np.array(item["audio"]["array"], dtype=np.float32)
            sr          = item["audio"]["sampling_rate"]
            waveform    = torch.tensor(audio_array).unsqueeze(0)

            if sr != TARGET_SR:
                import torchaudio.transforms as T
                waveform = T.Resample(sr, TARGET_SR)(waveform)

            waveform = bandpass_filter(waveform)
            waveform = vad_trim(waveform)
            waveform = rms_normalize(waveform)

            if self.augment:
                waveform = augment_waveform(waveform)

            features = extract_logmel(waveform) if self.feature == "logmel" else extract_mfcc(waveform)

            if self.augment:
                features = apply_spec_augment(features)

            transcript = normalize_arabic(item["sentence"])
            label_ids  = torch.tensor(text_to_ids(transcript), dtype=torch.long)

            yield {"features": features, "labels": label_ids, "transcript": transcript}


# ─────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────
def get_dataloaders(
    root: str,
    batch_size: int = 16,
    num_workers: int = 4,
    feature: str = "logmel",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train, val, test) DataLoaders for the local CV-Arabic layout."""

    train_ds = CommonVoiceArabic(root, split="train", feature=feature, augment=True)
    val_ds   = CommonVoiceArabic(root, split="dev",   feature=feature, augment=False)
    test_ds  = CommonVoiceArabic(root, split="test",  feature=feature, augment=False)

    kwargs = dict(collate_fn=collate_fn, num_workers=num_workers, pin_memory=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kwargs)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **kwargs)

    return train_loader, val_loader, test_loader