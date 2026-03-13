from typing import List, Sequence, Tuple

from .processing import Sample


def split_dataset(samples: Sequence[Sample], val_ratio: float) -> Tuple[List[Sample], List[Sample], str]:
    has_split = any("train" in str(p["img"]) or "valid" in str(p["img"]) or "val" in str(p["img"]) for p in samples)

    if has_split:
        train_set = [p for p in samples if "train" in str(p["img"])]
        val_set = [p for p in samples if "valid" in str(p["img"]) or "val" in str(p["img"])]
        if not val_set:
            val_set = [p for p in samples if "test" in str(p["img"])]
        msg = f"Pre-defined splits — Train: {len(train_set)} | Val: {len(val_set)}"
    else:
        val_n = max(1, int(len(samples) * val_ratio))
        val_set = list(samples[:val_n])
        train_set = list(samples[val_n:])
        msg = f"Random split {int((1 - val_ratio) * 100)}/{int(val_ratio * 100)} — Train: {len(train_set)} | Val: {len(val_set)}"

    return train_set, val_set, msg
