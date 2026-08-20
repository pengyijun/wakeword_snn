"""Run inference on a .wav file with the trained keyword-spotting SNN.

A 1-second window is slid over the audio (default hop 0.1 s), and the model
classifies each window into one of the Speech Commands classes (30 keywords +
"silence"), instead of only checking the first second.

Usage:
    python infer.py path/to/audio.wav
    python infer.py path/to/audio.wav --checkpoint best_spikecnn.pth --hop 0.1
"""

import argparse

import numpy as np
import librosa
import torch
from spikingjelly.activation_based import functional

from model import SpikeCNN
from train import (
    DEVICE, SAMPLE_RATE,
    prepare_input, normalize_mfcc, mfcc_from_audio,
    CLASS_NAMES,
)

CHECKPOINT = "best_spikecnn.pth"

LABELS = {i: name for i, name in enumerate(CLASS_NAMES)}


def load_model(checkpoint_path=CHECKPOINT, device=DEVICE):
    model = SpikeCNN().to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    return model


@torch.no_grad()
def predict(model, wav_path, device=DEVICE, hop=0.1):
    """Slide a 1-second window over the audio and return the best match.

    Returns (class_id, confidence, probs, timestamp) where ``confidence`` is the
    probability of the top class in the best-scoring window, and ``timestamp``
    is the start (seconds) of that window.
    """
    model.eval()

    y, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    win_len = SAMPLE_RATE  # 1 second
    if len(y) < win_len:
        y = np.pad(y, (0, win_len - len(y)))

    hop_len = int(hop * SAMPLE_RATE)

    best_score = -1.0
    best_probs = None
    best_t = 0.0

    for start in range(0, len(y) - win_len + 1, hop_len):
        seg = y[start:start + win_len]

        mfcc = torch.from_numpy(mfcc_from_audio(seg))
        mfcc = normalize_mfcc(mfcc)
        x = prepare_input(mfcc.unsqueeze(0)).to(device)

        functional.reset_net(model)
        out = model(x).mean(dim=0)
        probs = torch.softmax(out, dim=1)[0]

        score = float(probs.max())
        if score > best_score:
            best_score = score
            best_probs = probs.cpu().numpy()
            best_t = start / SAMPLE_RATE

    class_id = int(np.argmax(best_probs))
    return class_id, best_score, best_probs, best_t


def main():
    parser = argparse.ArgumentParser(
        description="Keyword-spotting inference (sliding window) on a wav"
    )
    parser.add_argument("audio", help="path to a .wav file")
    parser.add_argument(
        "--checkpoint", default=CHECKPOINT,
        help="path to the checkpoint (default: best_spikecnn.pth)"
    )
    parser.add_argument(
        "--hop", type=float, default=0.1,
        help="sliding-window step in seconds (default: 0.1)"
    )
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    class_id, confidence, probs, timestamp = predict(model, args.audio, hop=args.hop)

    top3 = np.argsort(probs)[::-1][:3]

    print()
    print(f"音频: {args.audio}")
    print(f"结果: {LABELS[class_id]}  置信度: {confidence:.3f}")
    print(f"触发窗口起点: {timestamp:.2f}s")
    print("Top-3:")
    for i in top3:
        print(f"  {LABELS[i]:>10}  {probs[i]:.3f}")


if __name__ == "__main__":
    main()
