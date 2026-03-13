from pathlib import Path
from typing import List, Tuple

import kagglehub

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def download_dataset(dataset_id: str) -> Path:
    return Path(kagglehub.dataset_download(dataset_id))


def find_yolo_pairs(root: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for img in root.rglob("*"):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = img.with_suffix(".txt")
        if not lbl.exists():
            lbl = Path(str(img.parent).replace("images", "labels")) / (img.stem + ".txt")
        if lbl.exists():
            pairs.append((img, lbl))
    return pairs
