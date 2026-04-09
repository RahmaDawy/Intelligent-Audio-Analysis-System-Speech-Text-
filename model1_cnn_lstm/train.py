"""
model1_cnn_lstm/train.py
------------------------
Training script for Model 1: CNN + BiLSTM + CTC

Usage:
    python -m model1_cnn_lstm.train \
        --data_root /path/to/cv-corpus/ar \
        --output_dir ./checkpoints/model1 \
        --epochs 80 \
        --batch_size 32 \
        --lr 1e-3

Typical training time on a T4 GPU:
    ~3-4 hours for 80 epochs on Common Voice Arabic (~45k utterances)
"""

import os
import sys
import argparse
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model1_cnn_lstm.model import CNNBiLSTMASR, CTCCriterion
from data.dataset import get_dataloaders
from evaluation.metrics import compute_wer_cer
from utils.text_utils import greedy_ctc_decode, normalize_arabic


# ─────────────────────────────────────────────
# Training configuration
# ─────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(description="Train CNN+BiLSTM Arabic ASR")
    p.add_argument("--data_root",   required=True,        help="Path to CV Arabic root")
    p.add_argument("--output_dir",  default="./checkpoints/model1")
    p.add_argument("--epochs",      type=int,   default=80)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--patience",    type=int,   default=10,
                   help="Early stopping patience (epochs)")
    p.add_argument("--feature",     default="logmel",
                   choices=["logmel", "mfcc"])
    p.add_argument("--grad_clip",   type=float, default=5.0)
    p.add_argument("--wandb",       action="store_true", help="Log to Weights & Biases")
    return p.parse_args()


# ─────────────────────────────────────────────
# One epoch train / eval
# ─────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, device, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_refs, all_hyps = [], []
    grad_clip_val = 5.0

    with torch.set_grad_enabled(is_train):
        for batch in tqdm(loader, desc="train" if is_train else "val ", leave=False):
            if batch is None:
                continue

            features      = batch["features"].to(device)        # [B,1,F,T]
            labels        = batch["labels"].to(device)           # [B,L]
            feat_lengths  = batch["feat_lengths"].to(device)
            label_lengths = batch["label_lengths"].to(device)
            transcripts   = batch["transcripts"]

            log_probs, out_lengths = model(features, feat_lengths)

            loss = criterion(log_probs, labels, out_lengths, label_lengths)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_val)
                optimizer.step()

            total_loss += loss.item()

            # Decode for WER (every batch during val; every 10th during train)
            if not is_train:
                lp_t = log_probs.permute(1, 0, 2)   # [B, T, V]
                for i in range(lp_t.shape[0]):
                    hyp = greedy_ctc_decode(lp_t[i])
                    ref = normalize_arabic(transcripts[i])
                    all_refs.append(ref)
                    all_hyps.append(hyp)

    avg_loss = total_loss / max(len(loader), 1)
    wer_score, cer_score = 0.0, 0.0
    if all_refs:
        wer_score, cer_score = compute_wer_cer(all_refs, all_hyps)

    return avg_loss, wer_score, cer_score


# ─────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Optional W&B
    if args.wandb:
        import wandb
        wandb.init(project="arabic-asr-cnn-lstm", config=vars(args))

    # Data
    print("Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        feature=args.feature,
    )

    # Model
    model = CNNBiLSTMASR().to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    criterion = CTCCriterion(blank_idx=0)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5,
        patience=5, verbose=True, min_lr=1e-6,
    )

    # Training state
    best_val_wer    = float('inf')
    patience_count  = 0
    history         = []

    print(f"\nStarting training for {args.epochs} epochs...\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, is_train=True
        )
        val_loss, val_wer, val_cer = run_epoch(
            model, val_loader, criterion, optimizer, device, is_train=False
        )

        scheduler.step(val_wer)
        elapsed = time.time() - t0

        log = {
            "epoch"     : epoch,
            "train_loss": round(train_loss, 4),
            "val_loss"  : round(val_loss,   4),
            "val_wer"   : round(val_wer,    4),
            "val_cer"   : round(val_cer,    4),
            "lr"        : optimizer.param_groups[0]['lr'],
        }
        history.append(log)

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss {train_loss:.4f}/{val_loss:.4f} | "
            f"WER {val_wer:.4f} | CER {val_cer:.4f} | "
            f"LR {log['lr']:.2e} | {elapsed:.1f}s"
        )

        if args.wandb:
            import wandb
            wandb.log(log)

        # Save best checkpoint
        if val_wer < best_val_wer:
            best_val_wer = val_wer
            patience_count = 0
            checkpoint = {
                "epoch"      : epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_wer"    : val_wer,
                "val_cer"    : val_cer,
                "args"       : vars(args),
            }
            torch.save(checkpoint, output_dir / "best_model.pt")
            print(f"  ✓ New best WER: {val_wer:.4f} — checkpoint saved.")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"\nEarly stopping triggered after {epoch} epochs.")
                break

    # Final evaluation on test set
    print("\nLoading best checkpoint for test evaluation...")
    ckpt = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])

    _, test_wer, test_cer = run_epoch(
        model, test_loader, criterion, optimizer, device, is_train=False
    )
    print(f"\n{'='*50}")
    print(f"  Model 1 (CNN+BiLSTM) — Test Results")
    print(f"  WER : {test_wer:.4f}  ({test_wer*100:.2f}%)")
    print(f"  CER : {test_cer:.4f}  ({test_cer*100:.2f}%)")
    print(f"{'='*50}\n")

    # Save training history
    import json
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    if args.wandb:
        import wandb
        wandb.log({"test_wer": test_wer, "test_cer": test_cer})
        wandb.finish()

    return test_wer, test_cer


if __name__ == "__main__":
    args = get_args()
    train(args)