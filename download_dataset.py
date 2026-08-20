"""Download the Speech Commands dataset that ``train.py`` requires.

``train.py`` reads MFCCs from ``data_speech_commands_v0.01/``, which must
contain one folder per keyword (1-second wav clips) plus ``_background_noise_/``
(long noise recordings that are sliced up to build the "silence" class).

This script downloads the official Speech Commands v0.01 tarball and unpacks
*only* the folders ``train.py`` needs, so the 8-keyword + silence task is kept
identical to the current setup.

Run with:  python download_dataset.py
"""

import os
import shutil
import tarfile
import urllib.request

# ============================================================
# Configuration
# ============================================================

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz"
TARBALL = "speech_commands_v0.01.tar.gz"
DATA_ROOT = "data_speech_commands_v0.01"

# Keyword folders to keep. ``train.py`` creates one class per word folder it
# finds, so this list *defines* the classes. The current project trains on
# these 8 keywords (+ the synthesized "silence" class = 9 classes total).
KEYWORDS = ["down", "go", "no", "off", "on", "stop", "up", "yes"]

# _background_noise_ is not a keyword but is mandatory: train.py slices its
# long recordings into random 1-second "silence" samples.
ALSO_KEEP = ["_background_noise_"]


# ============================================================
# Download / extract helpers
# ============================================================

def _progress_hook(block_num, block_size, total_size):
    """Print a simple download progress percentage."""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0, downloaded * 100.0 / total_size)
        print(f"\r  downloading: {downloaded / 1e6:7.1f} / "
              f"{total_size / 1e6:.1f} MB ({percent:5.1f}%)", end="", flush=True)


def _find_audio_root(extracted_dir):
    """Return the directory that directly contains the word folders.

    The v0.01 tarball may or may not wrap everything in a top-level folder,
    so detect it instead of assuming a fixed layout.
    """
    if os.path.isdir(os.path.join(extracted_dir, "_background_noise_")):
        return extracted_dir

    for name in os.listdir(extracted_dir):
        candidate = os.path.join(extracted_dir, name)
        if os.path.isdir(os.path.join(candidate, "_background_noise_")):
            return candidate

    raise FileNotFoundError(
        "Could not locate the _background_noise_ folder inside the archive. "
        "The tarball layout may have changed."
    )


def _count_wavs(directory):
    return sum(
        1 for f in os.listdir(directory) if f.lower().endswith(".wav")
    )


# ============================================================
# Main
# ============================================================

def main():
    # 1. Download (skip if the tarball is already present).
    if not os.path.exists(TARBALL):
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, TARBALL, reporthook=_progress_hook)
        print("\nDownload complete.")
    else:
        print(f"Using existing {TARBALL} (delete it to force a fresh download).")

    # 2. Extract into a temporary directory.
    extract_dir = "._speech_commands_extract"
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)

    print("Extracting ...")
    with tarfile.open(TARBALL, "r:gz") as tar:
        tar.extractall(extract_dir)

    audio_root = _find_audio_root(extract_dir)

    # 3. Copy only the folders train.py needs.
    os.makedirs(DATA_ROOT, exist_ok=True)
    print(f"Copying keyword + noise folders into {DATA_ROOT}/ ...")

    for name in KEYWORDS + ALSO_KEEP:
        src = os.path.join(audio_root, name)
        dst = os.path.join(DATA_ROOT, name)
        if not os.path.isdir(src):
            print(f"  WARNING: {name!r} not found in the archive; skipped.")
            continue
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"  {name:<20s} {_count_wavs(dst)} wav files")

    shutil.rmtree(extract_dir)
    print(f"\nDone. Dataset ready in {DATA_ROOT}/")
    print("You can now run:  python train.py")


if __name__ == "__main__":
    main()
