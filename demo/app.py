"""
demo/app.py
-----------
Gradio demo interface comparing both models side by side.

Deploy to HuggingFace Spaces for free hosting:
    gradio deploy

Local run:
    python demo/app.py
"""

import sys
import os
import time
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
import torch
import numpy as np

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL1_CHECKPOINT = os.environ.get("MODEL1_PATH", "./checkpoints/model1/best_model.pt")
MODEL2_CHECKPOINT = os.environ.get("MODEL2_PATH", "./checkpoints/model2/final")
USE_WHISPER_BASE  = not Path(MODEL2_CHECKPOINT).exists()   # fallback to base model

# ─────────────────────────────────────────────
# Lazy model loading
# ─────────────────────────────────────────────
_models = {}

def get_model1():
    if "model1" not in _models:
        try:
            from model1_cnn_lstm.inference import CNNLSTMTranscriber
            _models["model1"] = CNNLSTMTranscriber(MODEL1_CHECKPOINT)
        except Exception as e:
            _models["model1"] = None
            print(f"[Demo] Model 1 not available: {e}")
    return _models["model1"]

def get_model2():
    if "model2" not in _models:
        from model2_whisper.inference import WhisperTranscriber
        path = "openai/whisper-large-v3" if USE_WHISPER_BASE else MODEL2_CHECKPOINT
        _models["model2"] = WhisperTranscriber(path, use_pipeline=True)
    return _models["model2"]


# ─────────────────────────────────────────────
# Core transcription function
# ─────────────────────────────────────────────
def transcribe_both(audio_path: str):
    """Run both models on the same audio and return results."""
    if audio_path is None:
        return "No audio provided.", "No audio provided.", "—", "—", "—"

    results = {}

    # Model 1: CNN + BiLSTM
    t0 = time.time()
    model1 = get_model1()
    if model1 is not None:
        try:
            text1 = model1.transcribe(audio_path)
            time1 = f"{time.time() - t0:.2f}s"
        except Exception as e:
            text1 = f"Error: {e}"
            time1 = "—"
    else:
        text1 = "Model 1 checkpoint not found. Train first with model1_cnn_lstm/train.py"
        time1 = "—"

    # Model 2: Whisper-large-v3
    t0 = time.time()
    model2 = get_model2()
    try:
        result2 = model2.transcribe(audio_path, timestamps=False)
        text2   = result2["text"]
        time2   = f"{time.time() - t0:.2f}s"
    except Exception as e:
        text2 = f"Error: {e}"
        time2 = "—"

    # WER comparison (if both succeeded)
    wer_info = "Train both models and evaluate on a test set to compare WER."

    model_label = "openai/whisper-large-v3 (fine-tuned)" if not USE_WHISPER_BASE \
                  else "openai/whisper-large-v3 (base — fine-tune for better Arabic results)"

    return text1, text2, time1, time2, model_label


# ─────────────────────────────────────────────
# Gradio interface
# ─────────────────────────────────────────────
CSS = """
#title { text-align: center; direction: ltr; }
.arabic-output textarea { direction: rtl; font-size: 1.2em; font-family: 'Amiri', serif; }
.metric-box { background: var(--background-fill-secondary); border-radius: 8px; padding: 8px; }
"""

with gr.Blocks(css=CSS, title="Arabic ASR — Dual Model Demo", theme=gr.themes.Soft()) as demo:

    gr.HTML("""
    <div id="title">
        <h1>🎙️ Arabic Speech Recognition</h1>
        <h3>نظام التعرف على الكلام العربي</h3>
        <p>Compare <b>Model 1: CNN + BiLSTM (CTC)</b> vs <b>Model 2: Whisper-large-v3</b></p>
    </div>
    """)

    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Audio Input — Upload or Record (Arabic Speech)",
        )

    with gr.Row():
        submit_btn = gr.Button("Transcribe Both Models", variant="primary", size="lg")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Model 1: CNN + BiLSTM")
            gr.Markdown("*Custom deep learning model trained from scratch*")
            out1 = gr.Textbox(
                label="Arabic Transcript",
                rtl=True,
                lines=5,
                elem_classes=["arabic-output"],
                placeholder="النص سيظهر هنا..."
            )
            time1 = gr.Textbox(label="Inference time", scale=1, max_lines=1)

        with gr.Column():
            gr.Markdown("### Model 2: Whisper-large-v3")
            gr.Markdown("*State-of-the-art multilingual ASR, fine-tuned on Arabic*")
            out2 = gr.Textbox(
                label="Arabic Transcript",
                rtl=True,
                lines=5,
                elem_classes=["arabic-output"],
                placeholder="النص سيظهر هنا..."
            )
            time2 = gr.Textbox(label="Inference time", scale=1, max_lines=1)

    model2_label = gr.Textbox(label="Model 2 variant", interactive=False)

    gr.Markdown("""
    ---
    ### Expected Performance (Mozilla Common Voice Arabic)
    | Model | WER | CER | Notes |
    |-------|-----|-----|-------|
    | CNN + BiLSTM (Model 1) | ~40-55% | ~25-35% | Trained from scratch |
    | Whisper-large-v3 base  | ~12-18% | ~8-12%  | Zero-shot Arabic |
    | Whisper-large-v3 fine-tuned | ~8-13% | ~5-8% | Fine-tuned on CV Arabic |

    **Metrics**: WER = Word Error Rate, CER = Character Error Rate (lower is better)
    """)

    submit_btn.click(
        fn=transcribe_both,
        inputs=[audio_input],
        outputs=[out1, out2, time1, time2, model2_label],
    )

    gr.Examples(
        examples=[],
        inputs=[audio_input],
        label="Example audio files (add .wav files here)",
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )