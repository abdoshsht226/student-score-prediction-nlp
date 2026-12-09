"""Download the PERSUADE 2.0 training CSV from the link published by its authors.

Source: https://github.com/scrosseye/persuade_corpus_2.0 (CC BY 4.0).
Usage:  python -m scorepred.data.acquire
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from scorepred.config import load_config, raw_csv_path

EXPECTED_BYTES = 616_894_963  # size of the file published on 2024-11-14


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    cfg = load_config()
    dest = raw_csv_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[acquire] already present: {dest}")
    else:
        import gdown  # imported lazily: only needed for acquisition

        url = f"https://drive.google.com/uc?id={cfg['dataset']['gdrive_id']}"
        print(f"[acquire] downloading {url} -> {dest}")
        gdown.download(url, str(dest), quiet=False)
    size = dest.stat().st_size
    if size != EXPECTED_BYTES:
        print(f"[acquire] WARNING: size {size} differs from expected {EXPECTED_BYTES}; "
              "the authors may have updated the file.")
    print(f"[acquire] sha256={sha256(dest)}")
    return dest


def download_nltk_resources() -> None:
    import nltk

    for res in ("wordnet", "omw-1.4"):
        nltk.download(res, quiet=True)
    print("[acquire] NLTK WordNet resources ready")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()
    download(force=args.force)
    download_nltk_resources()
