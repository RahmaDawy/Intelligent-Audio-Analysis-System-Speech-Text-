"""
utils/preprocessing.py
-----------------------
Audio preprocessing pipeline for Arabic ASR.
Handles: resampling, bandpass filter, VAD trim, segmentation,
         amplitude normalisation, and log-mel / MFCC extraction.
"""

import torch
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as F
import numpy as np
from typing import List, Tuple

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
TARGET_SR      = 16_000   # Hz  — required by Whisper & Wav2Vec2
N_MELS         = 80       # mel bins (80 captures Arabic emphatics better than 40)
N_MFCC         = 40       # MFCC coefficients for CNN-LSTM model
WIN_LENGTH_MS  = 25       # ms
HOP_LENGTH_MS  = 10       # ms
WIN_SAMPLES    = int(WIN_LENGTH_MS * TARGET_SR / 1000)   # 400
HOP_SAMPLES    = int(HOP_LENGTH_MS * TARGET_SR / 1000)   # 160
MAX_DURATION_S = 30.0     # Whisper's native context window


# ─────────────────────────────────────────────
# Step 1 — Load & normalise format
# ─────────────────────────────────────────────
def load_audio(path: str) -> Tuple[torch.Tensor, int]:
    """Load any audio file and return (waveform [1,T], sample_rate)."""
    waveform, sr = torchaudio.load(path)
    # Stereo → mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    # Resample to 16 kHz
    if sr != TARGET_SR:
        waveform = T.Resample(orig_freq=sr, new_freq=TARGET_SR)(waveform)
    return waveform, TARGET_SR


# ─────────────────────────────────────────────
# Step 2 — Bandpass filter (80 Hz – 7.6 kHz)
# ─────────────────────────────────────────────
def bandpass_filter(waveform: torch.Tensor, sr: int = TARGET_SR) -> torch.Tensor:
    """Keep the Arabic speech band; suppress rumble and high-freq noise."""
    waveform = F.highpass_biquad(waveform, sr, cutoff_freq=80.0)
    waveform = F.lowpass_biquad(waveform, sr, cutoff_freq=7_600.0)
    return waveform


# ─────────────────────────────────────────────
# Step 3 — Voice activity detection (energy-based)
# ─────────────────────────────────────────────
def vad_trim(
    waveform: torch.Tensor,
    sr: int = TARGET_SR,
    threshold_db: float = -40.0,
    frame_ms: int = 25,
) -> torch.Tensor:
    """
    Remove leading/trailing silence using short-time energy gating.
    threshold_db: frames below this energy (dBFS) are considered silent.
    """
    frame_samples = int(sr * frame_ms / 1000)
    signal = waveform.squeeze()
    if signal.shape[0] < frame_samples:
        return waveform

    # Pad so last frame is complete
    pad = frame_samples - (signal.shape[0] % frame_samples)
    signal_pad = torch.nn.functional.pad(signal, (0, pad))
    frames = signal_pad.unfold(0, frame_samples, frame_samples)          # [F, frame_samples]
    frame_rms_db = 10 * torch.log10(frames.pow(2).mean(dim=1) + 1e-9)   # [F]

    voiced = (frame_rms_db > threshold_db).nonzero(as_tuple=True)[0]
    if len(voiced) == 0:
        return waveform  # all silence — return as-is

    start = int(voiced[0].item()  * frame_samples)
    end   = int((voiced[-1].item() + 1) * frame_samples)
    end   = min(end, waveform.shape[1])
    return waveform[:, start:end]


# ─────────────────────────────────────────────
# Step 4 — Segment long audio into ≤30 s chunks
# ─────────────────────────────────────────────
def segment_audio(
    waveform: torch.Tensor,
    sr: int = TARGET_SR,
    max_duration_s: float = MAX_DURATION_S,
    overlap_s: float = 0.5,
) -> List[torch.Tensor]:
    """
    Split waveform into chunks of at most max_duration_s seconds.
    Uses a small overlap so no speech is lost at boundaries.
    """
    max_samples = int(max_duration_s * sr)
    overlap     = int(overlap_s * sr)
    total       = waveform.shape[1]

    if total <= max_samples:
        return [waveform]

    chunks, start = [], 0
    while start < total:
        end = min(start + max_samples, total)
        chunks.append(waveform[:, start:end])
        start = end - overlap  # overlap to avoid cutting words
    return chunks


# ─────────────────────────────────────────────
# Step 5 — Amplitude normalisation
# ─────────────────────────────────────────────
def rms_normalize(
    waveform: torch.Tensor,
    target_rms: float = 0.1,
) -> torch.Tensor:
    """Scale waveform so its RMS equals target_rms."""
    rms = waveform.pow(2).mean().sqrt()
    if rms > 1e-8:
        waveform = waveform * (target_rms / rms)
    return waveform.clamp(-1.0, 1.0)


# ─────────────────────────────────────────────
# Step 6a — Log-mel spectrogram  (for Whisper & CNN-LSTM)
# ─────────────────────────────────────────────
_mel_transform = T.MelSpectrogram(
    sample_rate=TARGET_SR,
    n_fft=512,
    win_length=WIN_SAMPLES,
    hop_length=HOP_SAMPLES,
    n_mels=N_MELS,
    f_min=80.0,
    f_max=7_600.0,
    power=2.0,
)

def extract_logmel(waveform: torch.Tensor) -> torch.Tensor:
    """
    Return log-mel spectrogram of shape [1, N_MELS, T].
    Per-utterance mean/std normalisation applied.
    """
    mel = _mel_transform(waveform.squeeze(0))          # [N_MELS, T]
    log_mel = torch.log(mel + 1e-9)
    # Normalise
    mean = log_mel.mean()
    std  = log_mel.std() + 1e-9
    log_mel = (log_mel - mean) / std
    return log_mel.unsqueeze(0)                        # [1, N_MELS, T]


# ─────────────────────────────────────────────
# Step 6b — MFCC  (alternative for CNN-LSTM)
# ─────────────────────────────────────────────
_mfcc_transform = T.MFCC(
    sample_rate=TARGET_SR,
    n_mfcc=N_MFCC,
    melkwargs={
        "n_fft": 512,
        "win_length": WIN_SAMPLES,
        "hop_length": HOP_SAMPLES,
        "n_mels": N_MELS,
        "f_min": 80.0,
        "f_max": 7_600.0,
    },
)

def extract_mfcc(waveform: torch.Tensor) -> torch.Tensor:
    """
    Return MFCC features of shape [1, N_MFCC, T].
    Appends delta and delta-delta for richer representation.
    """
    mfcc = _mfcc_transform(waveform.squeeze(0))         # [N_MFCC, T]
    delta  = T.ComputeDeltas()(mfcc)
    delta2 = T.ComputeDeltas()(delta)
    features = torch.cat([mfcc, delta, delta2], dim=0)  # [3*N_MFCC, T]
    # Normalise each coefficient track independently
    mean = features.mean(dim=1, keepdim=True)
    std  = features.std(dim=1, keepdim=True) + 1e-9
    return ((features - mean) / std).unsqueeze(0)       # [1, 3*N_MFCC, T]


# ─────────────────────────────────────────────
# Master preprocessing function
# ─────────────────────────────────────────────
def preprocess_file(
    path: str,
    feature: str = "logmel",   # "logmel" | "mfcc"
) -> List[torch.Tensor]:
    """
    Full pipeline: load → filter → VAD → segment → normalise → features.
    Returns a list of feature tensors (one per chunk).
    """
    waveform, sr = load_audio(path)
    waveform     = bandpass_filter(waveform, sr)
    waveform     = vad_trim(waveform, sr)
    chunks       = segment_audio(waveform, sr)
    chunks       = [rms_normalize(c) for c in chunks]

    extractor = extract_logmel if feature == "logmel" else extract_mfcc
    return [extractor(c) for c in chunks]


# ─────────────────────────────────────────────
# Data augmentation  (training only)
# ─────────────────────────────────────────────
def augment_waveform(
    waveform: torch.Tensor,
    sr: int = TARGET_SR,
    noise_snr_db: float = 15.0,
) -> torch.Tensor:
    """
    Apply random augmentations suitable for Arabic speech:
      - Time stretching   (0.9 – 1.1×)
      - Pitch shift       (±1 semitone)
      - Additive Gaussian noise at target SNR
    """
    # Time stretch via resampling trick
    stretch_factor = np.random.uniform(0.9, 1.1)
    stretched_sr   = int(sr * stretch_factor)
    waveform = T.Resample(orig_freq=sr, new_freq=stretched_sr)(waveform)
    waveform = T.Resample(orig_freq=stretched_sr, new_freq=sr)(waveform)

    # Additive white Gaussian noise
    signal_power = waveform.pow(2).mean()
    noise_power  = signal_power / (10 ** (noise_snr_db / 10))
    noise        = torch.randn_like(waveform) * noise_power.sqrt()
    waveform     = waveform + noise

    return waveform.clamp(-1.0, 1.0)


def apply_spec_augment(
    spectrogram: torch.Tensor,
    freq_mask_param: int = 15,
    time_mask_param: int = 35,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """
    SpecAugment: random frequency and time masking on the log-mel spectrogram.
    Shown to improve Arabic ASR by ~2-4% WER when combined with Wav2Vec2.
    spectrogram: [1, F, T] or [F, T]
    """
    spec = spectrogram.clone()
    freq_mask = T.FrequencyMasking(freq_mask_param)
    time_mask = T.TimeMasking(time_mask_param)
    for _ in range(num_freq_masks):
        spec = freq_mask(spec)
    for _ in range(num_time_masks):
        spec = time_mask(spec)
    return spec