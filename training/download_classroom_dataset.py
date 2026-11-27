"""Download and prepare real classroom behaviour datasets from Kaggle / Hugging Face / Roboflow.

This script fetches real classroom images and YOLO annotations (SCB Dataset)
for training the 8 classroom behaviour classes:
1. Attentive
2. Watching Phone
3. Writing
4. Standing
5. Bowed Down
6. Sleeping
7. Talking
8. Reading

Usage:
    python training/download_classroom_dataset.py
"""

from __future__ import annotations

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
import config

DATASET_URLS = {
    "handrise_read_write": "https://huggingface.co/datasets/wintonYF/SCB-Dataset/resolve/main/SCB5-Handrise-Read-write-2024-9-17/SCB5-Handrise-Read-write-2024-9-17.zip",
    "discuss": "https://huggingface.co/datasets/wintonYF/SCB-Dataset/resolve/main/SCB5-Discuss-2024-9-17/SCB5-Discuss-2024-9-17.zip",
}


def download_and_extract(dataset_key: str = "handrise_read_write", max_samples: int = 150) -> int:
    """Download real classroom dataset archive and extract into dataset/images/ and labels/."""
    url = DATASET_URLS.get(dataset_key, DATASET_URLS["handrise_read_write"])
    print(f"[*] Downloading real classroom behaviour dataset ({dataset_key})...")
    print(f"    Source: {url}")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    extracted_count = 0

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
            print(f"    Downloaded {len(data) / 1e6:.1f} MB. Extracting images...")

            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                file_list = zf.namelist()
                img_files = [f for f in file_list if f.lower().endswith((".jpg", ".jpeg", ".png")) and "train" in f][:max_samples]

                train_img_dir = config.IMAGES_DIR / "train"
                train_lbl_dir = config.LABELS_DIR / "train"
                train_img_dir.mkdir(parents=True, exist_ok=True)
                train_lbl_dir.mkdir(parents=True, exist_ok=True)

                for fpath in img_files:
                    fname = Path(fpath).name
                    # Extract image
                    with zf.open(fpath) as src, open(train_img_dir / fname, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                    # Look for corresponding label .txt
                    txt_candidate = fpath.replace("images", "labels").rsplit(".", 1)[0] + ".txt"
                    if txt_candidate in file_list:
                        with zf.open(txt_candidate) as src, open(train_lbl_dir / (Path(fname).stem + ".txt"), "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    extracted_count += 1

        print(f"[+] Successfully extracted {extracted_count} real classroom images into dataset/images/train/!")
        return extracted_count
    except Exception as exc:
        print(f"[-] Download/extract error: {exc}")
        return 0


if __name__ == "__main__":
    download_and_extract()
