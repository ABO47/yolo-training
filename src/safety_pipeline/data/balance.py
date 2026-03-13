from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .processing import Sample, class_counts


def balance_train_set(
    train_set: List[Sample],
    num_classes: int,
    max_oversample: int,
) -> Tuple[List[Sample], Dict[int, int], Dict[int, int], int, List[str], List[str]]:
    counts_before = class_counts(train_set)
    sorted_counts = sorted(counts_before.values())
    median_count = sorted_counts[len(sorted_counts) // 2] if sorted_counts else 1
    target_boxes = median_count

    class_pool: Dict[int, List[Sample]] = defaultdict(list)
    for item in train_set:
        for cid in item["classes"]:
            class_pool[cid].append(item)
    for cid in class_pool:
        class_pool[cid].sort(key=lambda x: len(x["classes"]))

    extra_copy_count: Dict[str, int] = defaultdict(int)
    oversampled: List[Sample] = list(train_set)
    info_msgs: List[str] = []
    warning_msgs: List[str] = []

    for cid in range(num_classes):
        current = counts_before.get(cid, 0)
        if current == 0:
            warning_msgs.append(f"[WARN] Class {cid} has no samples")
            continue
        if current >= target_boxes:
            info_msgs.append(f"[{cid}] skip (count {current} >= target {target_boxes})")
            continue

        pool = class_pool.get(cid, [])
        avg_boxes_per_img = current / max(1, len(pool))
        needed_imgs = int(np.ceil((target_boxes - current) / max(0.5, avg_boxes_per_img)))
        pool_cycle = pool * (needed_imgs // max(1, len(pool)) + 2)

        added = 0
        for item in pool_cycle:
            if added >= needed_imgs:
                break
            key = str(item["img"])
            if extra_copy_count[key] >= max_oversample:
                continue
            extra_copy_count[key] += 1
            oversampled.append({**item, "augment": True})
            added += 1

        info_msgs.append(f"[{cid}] +{added} copies (count {current} -> target {target_boxes})")

    counts_after = class_counts(oversampled)
    return oversampled, counts_before, counts_after, target_boxes, info_msgs, warning_msgs
