"""Download the M5 archive, verify it and extract the three files used.

Usage:
    uv run python scripts/download_data.py

The archive is Nixtla's mirror of the M5 competition data (see data/README.md).
Only calendar.csv, sales_train_evaluation.csv and sell_prices.csv are extracted.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from forecast.data import ARCHIVE_SHA256, FILE_SHA256, sha256

URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
ARCHIVE = RAW / "download" / "m5.zip"
TARGET = RAW / "m5"


def main() -> None:
    if all((TARGET / n).exists() and sha256(TARGET / n) == h for n, h in FILE_SHA256.items()):
        print("M5 files already present and verified.")
        return

    if not (ARCHIVE.exists() and sha256(ARCHIVE) == ARCHIVE_SHA256):
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL} (about 50 MB)")
        urllib.request.urlretrieve(URL, ARCHIVE)  # noqa: S310
        digest = sha256(ARCHIVE)
        if digest != ARCHIVE_SHA256:
            ARCHIVE.unlink()
            raise SystemExit(f"Archive checksum mismatch: got {digest}. File removed.")

    TARGET.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in FILE_SHA256:
            archive.extract(name, TARGET)
    for name, expected in FILE_SHA256.items():
        if sha256(TARGET / name) != expected:
            raise SystemExit(f"{name} does not match the recorded checksum.")
    print("Extracted and verified calendar.csv, sales_train_evaluation.csv, sell_prices.csv.")


if __name__ == "__main__":
    main()
