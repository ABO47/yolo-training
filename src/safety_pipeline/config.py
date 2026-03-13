import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class DatasetConfig:
    kaggle_id: str
    classes: List[str]
    val_ratio: float = 0.15
    max_oversample: int = 1
    workspace: Path = Path("yolo_safety_dataset")
    export_dir: Path = Path("/kaggle/working")


@dataclass
class TrainingConfig:
    model: str = "yolo11s.pt"
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    seed: int
    dataset: DatasetConfig
    training: TrainingConfig


def load_config(path: Path) -> Config:
    raw = json.loads(path.read_text())
    dataset_raw = raw["dataset"]
    training_raw = raw["training"]

    dataset = DatasetConfig(
        kaggle_id=dataset_raw["kaggle_id"],
        classes=list(dataset_raw["classes"]),
        val_ratio=float(dataset_raw.get("val_ratio", 0.15)),
        max_oversample=int(dataset_raw.get("max_oversample", 1)),
        workspace=Path(dataset_raw.get("workspace", "yolo_safety_dataset")),
        export_dir=Path(dataset_raw.get("export_dir", "/kaggle/working")),
    )

    training_args = {k: v for k, v in training_raw.items() if k != "model"}
    training = TrainingConfig(
        model=training_raw.get("model", "yolo11s.pt"),
        args=training_args,
    )

    return Config(
        seed=int(raw.get("seed", 42)),
        dataset=dataset,
        training=training,
    )
