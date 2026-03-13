import random
from pathlib import Path
from typing import Tuple

import numpy as np

from .config import Config, load_config
from .data.balance import balance_train_set
from .data.dataset import download_dataset, find_yolo_pairs
from .data.processing import build_samples, class_counts
from .data.split import split_dataset
from .data.writer import ensure_workspace, write_data_yaml, write_split
from .training.exporter import copy_best, export_to_onnx, locate_best_weight
from .training.trainer import train_model
from .training.validation import per_class_ap50, validate_model


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _cls_weights(counts_after, num_classes: int) -> Tuple[list, float]:
    counts_list = [counts_after.get(c, 1) for c in range(num_classes)]
    sorted_after = sorted(counts_list)
    median_after = sorted_after[len(sorted_after) // 2] if sorted_after else 1
    cls_weights = [round(min(5.0, median_after / c), 4) for c in counts_list]
    effective = round(max(cls_weights), 4)
    return cls_weights, effective


def run_pipeline(config_path: Path = Path("configs/default.json"), cache_override=None) -> None:
    config: Config = load_config(config_path)
    set_seeds(config.seed)

    print("Downloading construction site safety dataset...")
    ds_path = download_dataset(config.dataset.kaggle_id)
    print(f"Dataset path: {ds_path}")

    pairs = find_yolo_pairs(ds_path)
    print(f"Found {len(pairs)} image/label pairs")

    samples, skipped = build_samples(pairs, len(config.dataset.classes))
    print(f"Valid: {len(samples)} | Skipped: {skipped}")

    random.shuffle(samples)
    train_set, val_set, split_msg = split_dataset(samples, config.dataset.val_ratio)
    print(split_msg)

    counts_before = class_counts(train_set)
    max_c = max(counts_before.values()) if counts_before else 1
    print("\nTrain class distribution (before balancing):")
    for cid, name in enumerate(config.dataset.classes):
        cnt = counts_before.get(cid, 0)
        bar = "#" * int(30 * cnt / max_c) if max_c else ""
        print(f"  [{cid}] {name:<18}: {cnt:>6}  {bar}")

    oversampled, counts_before, counts_after, target_boxes, info_msgs, warning_msgs = balance_train_set(
        train_set,
        len(config.dataset.classes),
        config.dataset.max_oversample,
    )

    print(f"\nBalancing — target boxes/class: {target_boxes} (median)")
    for msg in info_msgs:
        print("  " + msg)
    for warn in warning_msgs:
        print("  " + warn)

    print(f"\nTotal train images: {len(oversampled)}  (was {len(train_set)})")

    max_after = max(counts_after.values()) if counts_after else 1
    print("\nTrain class distribution (after balancing):")
    for cid, name in enumerate(config.dataset.classes):
        cnt = counts_after.get(cid, 0)
        bar = "#" * int(30 * cnt / max_after) if max_after else ""
        print(f"  [{cid}] {name:<18}: {cnt:>6}  {bar}")

    workspace = config.dataset.workspace
    ensure_workspace(workspace)
    print("\nWriting train split...")
    used_names = write_split(oversampled, workspace, "train")
    print("Writing val split...")
    write_split(val_set, workspace, "val", used_names)

    yaml_path = write_data_yaml(workspace, config.dataset.classes)
    print(f"data.yaml -> {yaml_path}")

    cls_weights, effective_cls_pw = _cls_weights(counts_after, len(config.dataset.classes))
    print("\nClass loss weights (cls_pw):")
    for cid, name in enumerate(config.dataset.classes):
        c = counts_after.get(cid, 1)
        w = cls_weights[cid]
        print(f"  [{cid}] {name:<18}: count={c:>6}  cls_pw={w:.4f}")
    print(f"\nEffective cls_pw passed to trainer: {effective_cls_pw}")

    train_args = dict(config.training.args)
    if cache_override is not None:
        train_args["cache"] = cache_override

    print("\n" + "=" * 60)
    print("Starting YOLO training...")
    print("=" * 60)
    results, model = train_model(
        config.training.model,
        yaml_path,
        config.seed,
        train_args,
    )

    print("\n" + "=" * 60)
    print("Training complete!")
    save_dir = Path(results.save_dir) if results is not None else Path(train_args.get("project", "runs")) / train_args.get("name", "exp")
    print(f"Results saved to: {save_dir}")
    print("=" * 60)

    best_src = locate_best_weight(save_dir)
    if best_src:
        dst = copy_best(best_src, config.dataset.export_dir)
        print(f"\n✔ best.pt -> {dst}")
    else:
        print("\n[WARN] best.pt not found — check runs/ directory")

    if best_src:
        onnx_path = export_to_onnx(best_src, config.dataset.export_dir)
        if onnx_path:
            print(f"✔ ONNX -> {onnx_path}")

    best_model_path = str(best_src) if best_src else config.training.model
    metrics = validate_model(best_model_path, str(yaml_path))

    print("\nPer-class AP50:")
    for line in per_class_ap50(metrics, config.dataset.classes):
        print("  " + line)


if __name__ == "__main__":
    run_pipeline()
