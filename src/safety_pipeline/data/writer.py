import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Set

import yaml

Sample = dict


def ensure_workspace(workspace: Path) -> None:
    for split in ("train", "val"):
        (workspace / "images" / split).mkdir(parents=True, exist_ok=True)
        (workspace / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_split(dataset: Iterable[Sample], workspace: Path, split: str, used_names: Optional[Set[str]] = None) -> Set[str]:
    images_dir = workspace / "images" / split
    labels_dir = workspace / "labels" / split
    used = set() if used_names is None else set(used_names)

    for item in dataset:
        src = item["img"]
        stem = src.stem
        name = stem
        counter = 0
        while name in used:
            counter += 1
            name = f"{stem}_dup{counter}"
        used.add(name)
        shutil.copy2(src, images_dir / (name + src.suffix))
        (labels_dir / (name + ".txt")).write_text("\n".join(item["lines"]))
    return used


def write_data_yaml(workspace: Path, classes: List[str]) -> Path:
    yaml_path = workspace / "data.yaml"
    data_yaml = {
        "path": str(workspace.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    return yaml_path
