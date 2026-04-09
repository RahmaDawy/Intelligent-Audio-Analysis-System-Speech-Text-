#!/usr/bin/env python3
"""
run.py — Master entry point for Arabic ASR project.
Handles: training, evaluation, demo launch, and model comparison.

Usage examples:
  # Train Model 1 (CNN + BiLSTM)
  python run.py train_model1 --data_root /path/to/cv-corpus/ar

  # Fine-tune Model 2 (Whisper-large-v3)
  python run.py train_model2 --data_root /path/to/cv-corpus/ar

  # Evaluate both models on test set
  python run.py evaluate --data_root /path/to/cv-corpus/ar

  # Launch demo
  python run.py demo

  # Transcribe a single file with both models
  python run.py transcribe --audio /path/to/audio.wav
"""

import sys
import argparse
from pathlib import Path


def cmd_train_model1(args):
    from model1_cnn_lstm.train import train, get_args as get_m1_args
    sys.argv = [
        "train",
        "--data_root",   args.data_root,
        "--output_dir",  args.output_dir or "./checkpoints/model1",
        "--epochs",      str(args.epochs or 80),
        "--batch_size",  str(args.batch_size or 32),
    ]
    if args.wandb:
        sys.argv.append("--wandb")
    train(get_m1_args())


def cmd_train_model2(args):
    from model2_whisper.finetune import finetune, get_args as get_m2_args
    sys.argv = [
        "finetune",
        "--data_root",  args.data_root,
        "--output_dir", args.output_dir or "./checkpoints/model2",
        "--epochs",     str(args.epochs or 15),
        "--batch_size", str(args.batch_size or 8),
    ]
    if args.wandb:
        sys.argv.append("--wandb")
    finetune(get_m2_args())


def cmd_evaluate(args):
    """Run both models on the test split and compare."""
    import torch
    from data.dataset import CommonVoiceArabic
    from model1_cnn_lstm.inference import CNNLSTMTranscriber
    from model2_whisper.inference import WhisperTranscriber
    from evaluation.metrics import compare_models, print_evaluation_report

    print("Loading test dataset...")
    test_ds = CommonVoiceArabic(args.data_root, split="test", feature="logmel")

    # Sample up to 500 for quick eval
    n = min(len(test_ds), 500)
    refs, hyps1, hyps2 = [], [], []

    m1 = CNNLSTMTranscriber(args.m1_ckpt or "./checkpoints/model1/best_model.pt")
    m2 = WhisperTranscriber(args.m2_ckpt or "./checkpoints/model2/final")

    print(f"Evaluating on {n} samples...")
    for i in range(n):
        item = test_ds[i]
        if item is None:
            continue
        # We need the audio path for inference — read back from dataset
        row = test_ds.samples.iloc[i]
        audio_path = str(test_ds.clips_dir / row['path'])

        refs.append(row['sentence'])
        hyps1.append(m1.transcribe(audio_path))
        hyps2.append(m2.transcribe(audio_path)["text"])

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n} done...")

    compare_models(refs, hyps1, hyps2)


def cmd_transcribe(args):
    """Transcribe a single audio file with both models."""
    from model1_cnn_lstm.inference import CNNLSTMTranscriber
    from model2_whisper.inference import WhisperTranscriber

    audio = args.audio
    print(f"\nTranscribing: {audio}\n")

    m1 = CNNLSTMTranscriber(args.m1_ckpt or "./checkpoints/model1/best_model.pt")
    m2 = WhisperTranscriber(args.m2_ckpt or "./checkpoints/model2/final")

    text1 = m1.transcribe(audio)
    result2 = m2.transcribe(audio)

    print(f"Model 1 (CNN+BiLSTM)  : {text1}")
    print(f"Model 2 (Whisper-v3)  : {result2['text']}")


def cmd_demo(args):
    import subprocess
    subprocess.run([sys.executable, "demo/app.py"])


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Arabic ASR — Master runner")
sub    = parser.add_subparsers(dest="command")

for name in ["train_model1", "train_model2", "evaluate"]:
    sp = sub.add_parser(name)
    sp.add_argument("--data_root",  required=(name != "demo"))
    sp.add_argument("--output_dir", default=None)
    sp.add_argument("--epochs",     type=int, default=None)
    sp.add_argument("--batch_size", type=int, default=None)
    sp.add_argument("--m1_ckpt",    default=None)
    sp.add_argument("--m2_ckpt",    default=None)
    sp.add_argument("--wandb",      action="store_true")

sp_t = sub.add_parser("transcribe")
sp_t.add_argument("--audio",    required=True)
sp_t.add_argument("--m1_ckpt",  default=None)
sp_t.add_argument("--m2_ckpt",  default=None)

sub.add_parser("demo")

args = parser.parse_args()

if args.command == "train_model1": cmd_train_model1(args)
elif args.command == "train_model2": cmd_train_model2(args)
elif args.command == "evaluate":   cmd_evaluate(args)
elif args.command == "transcribe": cmd_transcribe(args)
elif args.command == "demo":       cmd_demo(args)
else:
    parser.print_help()