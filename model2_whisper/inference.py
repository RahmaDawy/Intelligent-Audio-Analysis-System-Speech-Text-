"""
model2_whisper/inference.py
---------------------------
Inference module for Model 2: Fine-tuned Whisper-large-v3.
Handles single files, batches, and streaming audio.
"""

import sys
import torch
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

from utils.preprocessing import load_audio, bandpass_filter, vad_trim, rms_normalize, TARGET_SR
from utils.text_utils import normalize_arabic


class WhisperTranscriber:
    """
    High-level inference API for Model 2 (fine-tuned Whisper-large-v3).

    Usage:
        # Use fine-tuned checkpoint
        t = WhisperTranscriber("./checkpoints/model2/final")

        # Or use the base model directly (no fine-tuning needed for Arabic)
        t = WhisperTranscriber("openai/whisper-large-v3")

        text = t.transcribe("audio.wav")
        result_with_timestamps = t.transcribe("audio.wav", timestamps=True)
    """

    def __init__(
        self,
        model_path: str = "openai/whisper-large-v3",
        device: str = None,
        use_pipeline: bool = True,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_path   = model_path
        self.use_pipeline = use_pipeline
        self._load(model_path, use_pipeline)

    def _load(self, path: str, use_pipeline: bool):
        print(f"[Model 2] Loading Whisper from '{path}' on {self.device}...")

        if use_pipeline:
            # HuggingFace pipeline handles chunking, batching, timestamps
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=path,
                tokenizer=WhisperProcessor.from_pretrained(
                    path, language="Arabic", task="transcribe"
                ).tokenizer,
                feature_extractor=WhisperProcessor.from_pretrained(path).feature_extractor,
                device=0 if str(self.device) == "cuda" else -1,
                torch_dtype=torch.float16 if str(self.device) == "cuda" else torch.float32,
                chunk_length_s=30,
                stride_length_s=5,      # 5s overlap prevents boundary artifacts
            )
            self.processor = None
            self.model     = None
        else:
            # Direct model access (more control over decoding)
            self.processor = WhisperProcessor.from_pretrained(
                path, language="Arabic", task="transcribe"
            )
            self.model = WhisperForConditionalGeneration.from_pretrained(
                path,
                torch_dtype=torch.float16 if str(self.device) == "cuda" else torch.float32,
            ).to(self.device)
            self.model.eval()
            self.pipe = None

        print(f"[Model 2] Ready.")

    # ─────────────────────────────────────────
    # Primary transcription method
    # ─────────────────────────────────────────
    def transcribe(
        self,
        audio_input,           # str path | np.ndarray waveform | torch.Tensor
        timestamps: bool = False,
        normalize: bool = True,
        beam_size: int = 5,
    ) -> dict:
        """
        Transcribe audio to Arabic text.

        Args:
            audio_input : path to audio file, numpy array, or torch tensor
            timestamps  : return word/chunk timestamps
            normalize   : apply Arabic text normalisation to output
            beam_size   : beam search width (higher = better but slower)

        Returns:
            dict with keys:
              "text"   : full transcript string
              "chunks" : list of {text, timestamp} if timestamps=True
        """
        # Prepare audio array
        audio_array = self._prepare_audio(audio_input)

        if self.use_pipeline:
            result = self.pipe(
                audio_array,
                generate_kwargs={
                    "language": "arabic",
                    "task":     "transcribe",
                    "num_beams": beam_size,
                },
                return_timestamps=timestamps,
            )
            text   = result["text"]
            chunks = result.get("chunks", [])
        else:
            text, chunks = self._direct_transcribe(audio_array, beam_size, timestamps)

        if normalize:
            text = normalize_arabic(text)

        return {"text": text, "chunks": chunks}

    # ─────────────────────────────────────────
    # Direct model transcription (no pipeline)
    # ─────────────────────────────────────────
    @torch.no_grad()
    def _direct_transcribe(
        self,
        audio_array: np.ndarray,
        beam_size: int,
        timestamps: bool,
    ):
        inputs = self.processor(
            audio_array,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(
            self.device,
            dtype=torch.float16 if str(self.device) == "cuda" else torch.float32,
        )

        forced_ids = self.processor.get_decoder_prompt_ids(
            language="Arabic", task="transcribe"
        )

        generated_ids = self.model.generate(
            input_features,
            forced_decoder_ids=forced_ids,
            num_beams=beam_size,
            return_timestamps=timestamps,
        )

        transcription = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return transcription, []

    # ─────────────────────────────────────────
    # Batch transcription
    # ─────────────────────────────────────────
    def transcribe_batch(self, paths: list, **kwargs) -> list:
        return [self.transcribe(p, **kwargs)["text"] for p in paths]

    # ─────────────────────────────────────────
    # Audio loading helper
    # ─────────────────────────────────────────
    def _prepare_audio(self, audio_input) -> np.ndarray:
        if isinstance(audio_input, str):
            waveform, sr = load_audio(audio_input)
            waveform = bandpass_filter(waveform, sr)
            waveform = vad_trim(waveform, sr)
            waveform = rms_normalize(waveform)
            return waveform.squeeze().numpy()
        elif isinstance(audio_input, torch.Tensor):
            return audio_input.squeeze().numpy()
        elif isinstance(audio_input, np.ndarray):
            return audio_input
        else:
            raise ValueError(f"Unsupported audio_input type: {type(audio_input)}")