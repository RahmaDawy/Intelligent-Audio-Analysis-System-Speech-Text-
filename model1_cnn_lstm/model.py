"""
model1_cnn_lstm/model.py
------------------------
Model 1: CNN + Bidirectional LSTM Arabic ASR
============================================

Architecture overview
─────────────────────
  Input: Log-mel spectrogram  [B, 1, 80, T]
      │
  ┌───▼──────────────────────────────────┐
  │  CNN Feature Extractor               │
  │  Conv2D(1→32)  BN ReLU MaxPool       │
  │  Conv2D(32→64) BN ReLU MaxPool       │
  │  Conv2D(64→128) BN ReLU              │
  │  Conv2D(128→128) BN ReLU             │
  └───┬──────────────────────────────────┘
      │  Reshape → [B, T', 128*F']
      │
  ┌───▼──────────────────────────────────┐
  │  Bidirectional LSTM stack (3 layers) │
  │  hidden=256, dropout=0.3             │
  └───┬──────────────────────────────────┘
      │  [B, T', 512]
      │
  ┌───▼────────────────┐
  │  LayerNorm          │
  │  Dropout(0.2)       │
  │  Linear → VOCAB_SIZE│
  └───┬────────────────┘
      │  log_softmax
      ▼
  CTC Loss (training) / greedy/beam decode (inference)

Design choices for Arabic
─────────────────────────
- 80 mel bins (vs 40) to capture Arabic emphatic consonants
- 3-layer BiLSTM to model long-range dependencies (Arabic VSO word order)
- Aggressive dropout (0.3 LSTM + 0.2 linear) to prevent over-fitting on
  limited Arabic data
- Delta + delta-delta MFCCs optionally replace log-mel for faster training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from utils.text_utils import VOCAB_SIZE


# ─────────────────────────────────────────────
# Sub-module: CNN Feature Extractor
# ─────────────────────────────────────────────
class CNNEncoder(nn.Module):
    """
    Four-layer 2-D CNN that acts as an acoustic feature extractor.
    Compresses the frequency axis while preserving the time axis.

    Input  : [B, 1, F, T]   where F=80 (mel bins), T=time frames
    Output : [B, T', C]     where C is flattened freq × channel dim
    """

    def __init__(self, n_mels: int = 80):
        super().__init__()

        self.cnn = nn.Sequential(
            # Block 1: [B,1,80,T] → [B,32,40,T]
            nn.Conv2d(1,  32, kernel_size=(3,3), padding=(1,1), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2,1)),   # halve freq axis only

            # Block 2: [B,32,40,T] → [B,64,20,T]
            nn.Conv2d(32, 64, kernel_size=(3,3), padding=(1,1), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2,1)),

            # Block 3: [B,64,20,T] → [B,128,20,T]
            nn.Conv2d(64, 128, kernel_size=(3,3), padding=(1,1), bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Block 4: [B,128,20,T] → [B,128,20,T]
            nn.Conv2d(128, 128, kernel_size=(3,3), padding=(1,1), bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Compute output frequency bins after pooling
        # 80 → 40 → 20 (two MaxPool2d with (2,1))
        self.out_freq = n_mels // 4
        self.out_dim  = 128 * self.out_freq   # 128 * 20 = 2560

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 1, F, T]
        returns: [B, T, C]  — time-major for LSTM
        """
        x = self.cnn(x)                  # [B, 128, out_freq, T]
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)       # [B, T, C, F]
        x = x.reshape(B, T, C * F)      # [B, T, C*F]
        return x


# ─────────────────────────────────────────────
# Sub-module: Bidirectional LSTM
# ─────────────────────────────────────────────
class BiLSTMEncoder(nn.Module):
    """
    3-layer bidirectional LSTM.
    Input  : [B, T, input_dim]
    Output : [B, T, 2 * hidden_size]
    """

    def __init__(
        self,
        input_dim:   int = 2560,
        hidden_size: int = 256,
        num_layers:  int = 3,
        dropout:     float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dim = 2 * hidden_size  # 512

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor = None,
    ) -> torch.Tensor:
        """Pack sequences for efficiency when lengths are provided."""
        if lengths is not None:
            # Clamp lengths to actual sequence length to avoid CUDA errors
            lengths = lengths.clamp(max=x.shape[1]).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        else:
            out, _ = self.lstm(x)
        return out   # [B, T, 512]


# ─────────────────────────────────────────────
# Full CNN + BiLSTM Model
# ─────────────────────────────────────────────
class CNNBiLSTMASR(nn.Module):
    """
    End-to-end Arabic ASR: CNN feature extractor + BiLSTM encoder + CTC head.

    Args:
        n_mels      : number of mel bins (default 80)
        lstm_hidden : BiLSTM hidden size per direction (default 256 → 512 total)
        lstm_layers : number of BiLSTM layers (default 3)
        lstm_dropout: dropout between LSTM layers (default 0.3)
        vocab_size  : CTC output vocabulary size
    """

    def __init__(
        self,
        n_mels:       int   = 80,
        lstm_hidden:  int   = 256,
        lstm_layers:  int   = 3,
        lstm_dropout: float = 0.3,
        vocab_size:   int   = VOCAB_SIZE,
    ):
        super().__init__()

        self.cnn  = CNNEncoder(n_mels=n_mels)
        self.lstm = BiLSTMEncoder(
            input_dim=self.cnn.out_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=lstm_dropout,
        )
        self.norm    = nn.LayerNorm(self.lstm.out_dim)
        self.dropout = nn.Dropout(p=0.2)
        self.fc      = nn.Linear(self.lstm.out_dim, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x       : [B, 1, F, T]  — padded log-mel spectrograms
            lengths : [B]            — actual time lengths before padding

        Returns:
            log_probs   : [T, B, vocab_size]  — CTC-compatible log probabilities
            out_lengths : [B]                 — output lengths after CNN downsampling
        """
        # CNN: [B,1,F,T] → [B,T,C]
        x = self.cnn(x)

        # Adjust lengths for CNN (no time-axis pooling, so lengths unchanged here)
        # If you add temporal pooling, divide lengths accordingly
        if lengths is not None:
            out_lengths = lengths
        else:
            out_lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)

        # BiLSTM: [B,T,C] → [B,T,512]
        x = self.lstm(x, out_lengths)

        # Classifier head
        x = self.norm(x)
        x = self.dropout(x)
        x = self.fc(x)                              # [B, T, vocab_size]

        log_probs = F.log_softmax(x, dim=-1)
        log_probs = log_probs.permute(1, 0, 2)     # [T, B, vocab_size] for CTCLoss

        return log_probs, out_lengths

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# CTC Loss wrapper
# ─────────────────────────────────────────────
class CTCCriterion(nn.Module):
    """Wraps nn.CTCLoss with zero-infinity for training stability."""

    def __init__(self, blank_idx: int = 0):
        super().__init__()
        self.ctc = nn.CTCLoss(blank=blank_idx, reduction='mean', zero_infinity=True)

    def forward(
        self,
        log_probs:    torch.Tensor,  # [T, B, V]
        labels:       torch.Tensor,  # [B, L_max]
        input_lengths: torch.Tensor, # [B]
        label_lengths: torch.Tensor, # [B]
    ) -> torch.Tensor:
        # CTCLoss expects labels without padding — flatten
        targets = torch.cat([
            labels[i, :label_lengths[i]] for i in range(labels.shape[0])
        ])
        return self.ctc(log_probs, targets, input_lengths, label_lengths)


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────
if __name__ == "__main__":
    model = CNNBiLSTMASR()
    print(f"Model parameters: {model.count_parameters():,}")

    dummy_input  = torch.randn(4, 1, 80, 200)     # batch=4, 80 mel, 200 time
    dummy_lens   = torch.tensor([200, 180, 160, 150])
    log_probs, out_lens = model(dummy_input, dummy_lens)

    print(f"Output shape  : {log_probs.shape}")   # [T, B, vocab]
    print(f"Output lengths: {out_lens}")
    print("Model 1 architecture — OK")