"""Train the keyword-spotting (KWS) SNN on Speech Commands v0.01.

This is the main entry point: it owns the configuration, the audio
preprocessing, the dataset, and the training/evaluation loop.

Run with:  python train.py
"""

import os
import random

import numpy as np
import librosa

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from spikingjelly.activation_based import functional

from model import SpikeCNN


# ============================================================
# 1. Configuration
# ============================================================

DATA_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data_speech_commands_v0.01"
)

if not os.path.isdir(DATA_ROOT):
    raise FileNotFoundError(
        f"Data root not found: {DATA_ROOT}. "
        "Extract the Speech Commands dataset next to this script."
    )

SAMPLE_RATE = 16000

# Paper settings
N_MFCC = 40
N_FFT = 512
WIN_LENGTH = int(0.030 * SAMPLE_RATE)   # 30 ms
HOP_LENGTH = int(0.010 * SAMPLE_RATE)   # 10 ms

# Paper uses 10 simulation timesteps
T = 10

# Time-shift augmentation: randomly roll each training sample by up to
# MAX_SHIFT frames (1 frame = 10 ms) so the model becomes invariant to where
# the keyword appears inside the 1-second window.
MAX_SHIFT = 40

BATCH_SIZE = 16
EPOCHS = 30

LEARNING_RATE = 1e-3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 1b. Speech Commands class configuration
# ============================================================

# Every word folder under DATA_ROOT becomes a keyword class (sorted order),
# and the long background-noise recordings form a single "silence" class.
SILENCE_LABEL = "silence"
_BG_NOISE_DIR = "_background_noise_"
_EXCLUDED_DIRS = {_BG_NOISE_DIR, "_"}

# Number of 1-second silence clips to sample from the background noise, so the
# silence class is roughly as large as each keyword class.
N_SILENCE = 2300

# Noise-mixing augmentation (training only): with probability MIX_PROB, mix a
# random background-noise segment into a keyword clip at a random SNR.
MIX_PROB = 0.8
SNR_RANGE = (5.0, 20.0)


# ============================================================
# 2. Audio preprocessing
# ============================================================

def load_audio(path):
    audio, sr = librosa.load(
        path,
        sr=SAMPLE_RATE,
        mono=True
    )

    # Make exactly 1 second.
    target_length = SAMPLE_RATE

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        audio = audio[:target_length]

    return audio


def mfcc_from_audio(audio):
    """Compute the [98, 40] MFCC of a (roughly) 1-second mono audio array."""
    # librosa output: [40, number_of_frames]
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        center=True
    )

    # Paper expects [98, 40].
    mfcc = mfcc.T

    if mfcc.shape[0] < 98:
        pad = np.zeros(
            (98 - mfcc.shape[0], N_MFCC),
            dtype=np.float32
        )
        mfcc = np.concatenate([mfcc, pad], axis=0)
    elif mfcc.shape[0] > 98:
        mfcc = mfcc[:98]

    return mfcc.astype(np.float32)


def extract_mfcc(sample_id):
    """Compute the [98, 40] MFCC of a sample.

    ``sample_id`` is either a path to a keyword wav, or a
    ``("silence", noise_path, start_sample)`` tuple describing a 1-second
    slice of a background-noise recording.
    """
    if isinstance(sample_id, tuple):
        _, noise_path, start = sample_id
        y = get_noise_wavs()[noise_path][start:start + SAMPLE_RATE]
        if len(y) < SAMPLE_RATE:
            y = np.pad(y, (0, SAMPLE_RATE - len(y)))
        return mfcc_from_audio(y.astype(np.float32))
    return mfcc_from_audio(load_audio(sample_id))


def normalize_mfcc(mfcc):
    """Per-sample standardization, shared by training and inference."""
    return (mfcc - mfcc.mean()) / (mfcc.std() + 1e-5)


def time_shift_mfcc(mfcc, max_shift=MAX_SHIFT):
    """Randomly roll the MFCC along the time axis for augmentation.

    A circular shift (wraparound) makes the model invariant to the keyword's
    position inside the window, so it no longer relies on the training data's
    fixed alignment.
    """
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return mfcc
    return torch.roll(mfcc, shifts=shift, dims=0)


# ============================================================
# 3. Dataset
# ============================================================

def collect_wav_files(directories):
    files = []

    for directory in directories:
        if not os.path.isdir(directory):
            continue

        for filename in sorted(os.listdir(directory)):
            if filename.lower().endswith(".wav"):
                files.append(
                    os.path.join(directory, filename)
                )

    return files


def discover_keywords(root):
    """Sorted list of word-folder names under ``root`` (class ids 0..N-1)."""
    keywords = []
    for name in sorted(os.listdir(root)):
        if name in _EXCLUDED_DIRS:
            continue
        child = os.path.join(root, name)
        if not os.path.isdir(child):
            continue
        if not collect_wav_files([child]):
            continue
        keywords.append(name)
    return keywords


# Class names in label order: 30 keywords + "silence".
KEYWORDS = discover_keywords(DATA_ROOT)
CLASS_NAMES = KEYWORDS + [SILENCE_LABEL]
SILENCE_IDX = len(CLASS_NAMES) - 1
NUM_CLASSES = len(CLASS_NAMES)


# Background-noise waveforms, loaded once on first use (lazily, so importing
# this module for inference does not eagerly load ~400s of audio).
_NOISE_WAVS = None


def get_noise_wavs():
    global _NOISE_WAVS
    if _NOISE_WAVS is None:
        _NOISE_WAVS = {}
        noise_dir = os.path.join(DATA_ROOT, _BG_NOISE_DIR)
        for path in collect_wav_files([noise_dir]):
            y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            _NOISE_WAVS[path] = y.astype(np.float32)
    return _NOISE_WAVS


def add_noise(speech, noise_wavs):
    """Mix a random 1-second noise segment into ``speech`` at a random SNR."""
    path = random.choice(list(noise_wavs))
    noise = noise_wavs[path]
    start = random.randint(0, max(0, len(noise) - SAMPLE_RATE))
    n = noise[start:start + SAMPLE_RATE]
    if len(n) < SAMPLE_RATE:
        n = np.pad(n, (0, SAMPLE_RATE - len(n)))

    snr = random.uniform(*SNR_RANGE)
    speech_power = np.sqrt((speech ** 2).mean())
    noise_power = np.sqrt((n ** 2).mean())
    scale = speech_power / (noise_power * (10 ** (snr / 20.0)) + 1e-8)

    return np.clip(speech + scale * n, -1.0, 1.0)


def generate_silence_samples(noise_wavs, n=N_SILENCE, seed=42):
    """Deterministic set of ``n`` 1-second silence slices from the noise files."""
    rng = random.Random(seed)
    paths = list(noise_wavs)
    samples = []
    for _ in range(n):
        path = rng.choice(paths)
        length = len(noise_wavs[path])
        start = rng.randint(0, max(0, length - SAMPLE_RATE))
        samples.append(("silence", path, start))
    return samples


# Shared cache so the MFCC of every sample is computed exactly once across
# train/val/test and every epoch. Keyed by sample id (path string or a
# ("silence", noise_path, start) tuple).
_MFCC_CACHE = {}


class SpeechCommandsDataset(Dataset):

    def __init__(self, root, samples=None, augment=False):
        self.augment = augment
        self.noise_wavs = get_noise_wavs()

        if samples is not None:
            self.samples = list(samples)
        else:
            self.samples = []

            for i, keyword in enumerate(KEYWORDS):
                keyword_dir = os.path.join(root, keyword)
                for path in collect_wav_files([keyword_dir]):
                    self.samples.append((path, i))

            for sample_id in generate_silence_samples(self.noise_wavs, N_SILENCE):
                self.samples.append((sample_id, SILENCE_IDX))

        random.shuffle(self.samples)

        print(root, "samples:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id, label = self.samples[index]

        if isinstance(sample_id, tuple):
            # Silence slice: use the precomputed clean MFCC.
            mfcc = torch.from_numpy(_MFCC_CACHE[sample_id])
        elif self.augment and random.random() < MIX_PROB:
            # Keyword training sample: mix in random background noise at a
            # random SNR, then recompute the MFCC on the mixed waveform.
            speech = load_audio(sample_id)
            mixed = add_noise(speech, self.noise_wavs)
            mfcc = torch.from_numpy(mfcc_from_audio(mixed))
        else:
            # [98, 40] float32, served from the shared precomputed cache.
            mfcc = torch.from_numpy(_MFCC_CACHE[sample_id])

        if self.augment:
            mfcc = time_shift_mfcc(mfcc)

        mfcc = normalize_mfcc(mfcc)

        return mfcc, torch.tensor(label, dtype=torch.long)


def build_split_datasets(dataset_root):
    all_samples = SpeechCommandsDataset(dataset_root).samples

    if not all_samples:
        raise ValueError(
            f"No .wav files were found under {dataset_root}. "
            "Extract the Speech Commands dataset next to this script."
        )

    random.Random(42).shuffle(all_samples)

    total = len(all_samples)
    train_end = int(total * 0.8)
    val_end = train_end + int(total * 0.1)

    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]

    if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
        raise ValueError(
            f"Not enough samples were found to build train/val/test splits under {dataset_root}. "
            "Need at least 3 audio files for a valid split."
        )

    return (
        SpeechCommandsDataset(dataset_root, samples=train_samples, augment=True),
        SpeechCommandsDataset(dataset_root, samples=val_samples),
        SpeechCommandsDataset(dataset_root, samples=test_samples),
    )


def precompute_mfcc(datasets):
    """Compute the MFCC of every unique sample once into the shared cache."""
    all_ids = sorted(
        {s for ds in datasets for s, _ in ds.samples},
        key=str,  # sample ids mix str paths and ("silence", ...) tuples
    )

    for i, sample_id in enumerate(all_ids):
        _MFCC_CACHE[sample_id] = extract_mfcc(sample_id)
        if (i + 1) % 500 == 0 or i + 1 == len(all_ids):
            print(f"Precomputing MFCC: {i + 1}/{len(all_ids)}", flush=True)


# ============================================================
# 4. Forward preprocessing
# ============================================================

def prepare_input(x, time_steps=T):
    # x: [B, 98, 40] -> [T, B, 1, 98, 40]
    x = x.unsqueeze(1)       # [B, 1, 98, 40]
    x = x.unsqueeze(0)       # [1, B, 1, 98, 40]
    x = x.repeat(time_steps, 1, 1, 1, 1)
    return x


# ============================================================
# 5. Train / evaluate
# ============================================================

def train_one_epoch(model, optimizer, criterion, train_loader, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (mfcc, labels) in enumerate(train_loader):
        mfcc = mfcc.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        x = prepare_input(mfcc)

        optimizer.zero_grad()

        output_seq = model(x)
        output = output_seq.mean(dim=0)

        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        functional.reset_net(model)

        total_loss += loss.item()

        prediction = output.argmax(dim=1)
        correct += (prediction == labels).sum().item()
        total += labels.size(0)

        if batch_idx % 10 == 0 or batch_idx == len(train_loader) - 1:
            print(
                f"  batch {batch_idx + 1}/{len(train_loader)} "
                f"loss={loss.item():.4f}",
                flush=True
            )

    return total_loss / len(train_loader), correct / total


@torch.no_grad()
def evaluate(model, criterion, loader, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for mfcc, labels in loader:
        mfcc = mfcc.to(device)
        labels = labels.to(device)

        x = prepare_input(mfcc)

        output_seq = model(x)
        output = output_seq.mean(dim=0)

        loss = criterion(output, labels)
        total_loss += loss.item()

        prediction = output.argmax(dim=1)
        correct += (prediction == labels).sum().item()
        total += labels.size(0)

        functional.reset_net(model)

    return total_loss / len(loader), correct / total


# ============================================================
# 6. Main
# ============================================================

def main():
    print("Device:", DEVICE)
    print("Classes:", NUM_CLASSES, "->", CLASS_NAMES)

    train_dataset, val_dataset, test_dataset = build_split_datasets(DATA_ROOT)
    precompute_mfcc((train_dataset, val_dataset, test_dataset))

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True
    )

    model = SpikeCNN(num_classes=NUM_CLASSES).to(DEVICE)
    print(model)
    print("Flatten dimension:", model.flatten_dim)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, optimizer, criterion, train_loader, DEVICE)
        val_loss, val_acc = evaluate(model, criterion, val_loader, DEVICE)

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "val_acc": val_acc,
                    "epoch": epoch
                },
                "best_spikecnn.pth"
            )
            print("Best model saved.")

    checkpoint = torch.load("best_spikecnn.pth", map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model"])

    test_loss, test_acc = evaluate(model, criterion, test_loader, DEVICE)

    print()
    print("==============================")
    print("Best Validation Accuracy:", checkpoint["val_acc"])
    print("Test Accuracy:", test_acc)
    print("==============================")


if __name__ == "__main__":
    main()
