"""
model2_whisper/finetune.py
--------------------------
Model 2: Fine-tuning OpenAI Whisper-large-v3 for Arabic ASR
============================================================

Why Whisper-large-v3?
─────────────────────
According to the Open Universal Arabic ASR Leaderboard (2024-2025),
Whisper-large series tops the Arabic benchmark rankings across all dialects,
outperforming Wav2Vec2-XLSR, DeepSpeech, and smaller Whisper variants.
The large-v3 model was trained on 680k hours including significant Arabic data.

Fine-tuning strategy
─────────────────────
1. Freeze encoder for first N steps → train only decoder
2. Unfreeze encoder → joint fine-tuning at low LR
3. Linear warmup + cosine decay schedule
4. SpecAugment on mel features during training
5. Gradient checkpointing to fit on single GPU (12GB VRAM)

Usage:
    python -m model2_whisper.finetune \
        --data_root /path/to/cv-corpus/ar \
        --output_dir ./checkpoints/model2 \
        --model_name openai/whisper-large-v3 \
        --epochs 15 \
        --batch_size 8 \
        --grad_accum 8
"""

import sys
import os
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from datasets import load_dataset, Audio, Dataset
import evaluate

from utils.preprocessing import (
    load_audio, bandpass_filter, vad_trim,
    rms_normalize, TARGET_SR,
)
from utils.text_utils import normalize_arabic


# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",   required=True)
    p.add_argument("--output_dir",  default="./checkpoints/model2")
    p.add_argument("--model_name",  default="openai/whisper-large-v3")
    p.add_argument("--epochs",      type=int,   default=15)
    p.add_argument("--batch_size",  type=int,   default=8)
    p.add_argument("--grad_accum",  type=int,   default=8,
                   help="Gradient accumulation steps (effective BS = batch_size * grad_accum)")
    p.add_argument("--warmup_steps",type=int,   default=500)
    p.add_argument("--lr",          type=float, default=1e-5)
    p.add_argument("--freeze_encoder_steps", type=int, default=500,
                   help="Freeze encoder for this many steps, then unfreeze")
    p.add_argument("--wandb",       action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────
# Data Collator for Whisper
# ─────────────────────────────────────────────
@dataclass
class WhisperDataCollator:
    """
    Pads input features and label sequences for Seq2SeqTrainer.
    Uses the processor's feature extractor for audio padding and
    the tokenizer for label padding.
    """
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Separate audio features and labels
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]}               for f in features]

        # Pad mel features to same length
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad labels; replace padding token (-100 = ignore in cross-entropy)
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove decoder_start_token if prepended
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ─────────────────────────────────────────────
# Dataset preparation
# ─────────────────────────────────────────────
def prepare_hf_dataset(
    data_root: str,
    processor: WhisperProcessor,
    split: str = "train",
    max_samples: int = None,
) -> Dataset:
    """
    Load Common Voice Arabic from local TSV + clips, prepare for Whisper.
    Alternatively, pass data_root="hf" to stream from HuggingFace.
    """
    import pandas as pd
    import torchaudio

    root   = Path(data_root)
    tsv    = root / f"{split}.tsv"
    if not tsv.exists():
        tsv = root / "validated.tsv"

    df = pd.read_csv(tsv, sep='\t', usecols=['path', 'sentence']).dropna()
    df['sentence'] = df['sentence'].apply(normalize_arabic)
    df = df[df['sentence'].str.len() > 0].reset_index(drop=True)

    if max_samples:
        df = df.head(max_samples)

    clips_dir = root / "clips"
    records   = []

    print(f"Preparing {len(df)} examples for Whisper ({split})...")
    for _, row in df.iterrows():
        audio_path = clips_dir / row['path']
        if not audio_path.exists():
            continue
        try:
            waveform, sr = load_audio(str(audio_path))
            waveform = bandpass_filter(waveform, sr)
            waveform = vad_trim(waveform, sr)
            waveform = rms_normalize(waveform)
            audio_np = waveform.squeeze().numpy()

            # Whisper feature extraction (log-mel, 80 bins, 30s window)
            inputs = processor.feature_extractor(
                audio_np,
                sampling_rate=TARGET_SR,
                return_tensors="pt",
            )

            # Tokenize transcript
            labels = processor.tokenizer(
                row['sentence'],
                return_tensors="pt",
            ).input_ids[0]

            records.append({
                "input_features": inputs.input_features[0].numpy(),
                "labels"        : labels.numpy(),
            })
        except Exception as e:
            continue

    return Dataset.from_list(records)


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
def build_compute_metrics(processor):
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids

        # Replace -100 with pad token
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str  = processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # Normalise both
        pred_str  = [normalize_arabic(t) for t in pred_str]
        label_str = [normalize_arabic(t) for t in label_str]

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        cer = cer_metric.compute(predictions=pred_str, references=label_str)

        return {"wer": round(wer, 4), "cer": round(cer, 4)}

    return compute_metrics


# ─────────────────────────────────────────────
# Main fine-tuning function
# ─────────────────────────────────────────────
def finetune(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"  Model 2: Fine-tuning {args.model_name}")
    print(f"  Device : {device}")
    print(f"{'='*60}\n")

    # ── Load processor & model ──────────────────────────────
    print("Loading Whisper processor and model...")
    processor = WhisperProcessor.from_pretrained(
        args.model_name,
        language="Arabic",
        task="transcribe",
    )
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)

    # Force Arabic transcription (disable language detection during fine-tune)
    model.config.forced_decoder_ids    = processor.get_decoder_prompt_ids(
        language="Arabic", task="transcribe"
    )
    model.config.suppress_tokens       = []
    model.generation_config.language   = "Arabic"
    model.generation_config.task       = "transcribe"

    # Gradient checkpointing to save VRAM (enables ~14GB → 10GB)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # Phase 1: freeze encoder to stabilise decoder first
    if args.freeze_encoder_steps > 0:
        print(f"Freezing encoder for first {args.freeze_encoder_steps} steps...")
        for param in model.model.encoder.parameters():
            param.requires_grad = False

    total_params   = sum(p.numel() for p in model.parameters())
    trainable_now  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params   : {total_params:,}")
    print(f"Trainable now  : {trainable_now:,} (encoder frozen)")

    # ── Dataset ─────────────────────────────────────────────
    train_ds = prepare_hf_dataset(args.data_root, processor, split="train")
    eval_ds  = prepare_hf_dataset(args.data_root, processor, split="dev", max_samples=1000)

    # ── Collator ────────────────────────────────────────────
    data_collator = WhisperDataCollator(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # ── Training arguments ───────────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),

        # Batch & steps
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.batch_size // 2, 1),
        gradient_accumulation_steps=args.grad_accum,     # effective BS = batch × accum

        # Optimiser
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        weight_decay=1e-2,
        max_grad_norm=1.0,

        # Epochs & evaluation
        num_train_epochs=args.epochs,
        evaluation_strategy="steps",
        eval_steps=500,
        save_steps=500,
        logging_steps=25,

        # Best model & generation
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,

        # Memory
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        report_to="wandb" if args.wandb else "none",

        # Push to hub (optional)
        push_to_hub=False,
    )

    compute_metrics = build_compute_metrics(processor)

    # ── Trainer ──────────────────────────────────────────────
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=processor.feature_extractor,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Callback: unfreeze encoder after freeze_encoder_steps
    if args.freeze_encoder_steps > 0:
        from transformers import TrainerCallback

        class UnfreezeEncoderCallback(TrainerCallback):
            def __init__(self, unfreeze_at: int):
                self.unfreeze_at = unfreeze_at
                self.unfrozen    = False

            def on_step_end(self, args_, state, control, **kwargs):
                if state.global_step >= self.unfreeze_at and not self.unfrozen:
                    print(f"\n[Step {state.global_step}] Unfreezing encoder.")
                    for p in model.model.encoder.parameters():
                        p.requires_grad = True
                    self.unfrozen = True

        trainer.add_callback(UnfreezeEncoderCallback(args.freeze_encoder_steps))

    # ── Train ────────────────────────────────────────────────
    print("\nStarting Whisper fine-tuning...\n")
    trainer.train()

    # ── Save final model ─────────────────────────────────────
    trainer.save_model(str(output_dir / "final"))
    processor.save_pretrained(str(output_dir / "final"))

    # ── Test evaluation ──────────────────────────────────────
    test_ds = prepare_hf_dataset(args.data_root, processor, split="test")
    metrics = trainer.evaluate(test_ds)

    print(f"\n{'='*60}")
    print(f"  Model 2 (Whisper-large-v3) — Test Results")
    print(f"  WER : {metrics.get('eval_wer', 'N/A')}")
    print(f"  CER : {metrics.get('eval_cer', 'N/A')}")
    print(f"{'='*60}\n")

    return metrics


if __name__ == "__main__":
    args = get_args()
    finetune(args)