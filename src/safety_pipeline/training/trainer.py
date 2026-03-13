import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple


def _load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics", "-q"])
        from ultralytics import YOLO
    return YOLO


def train_model(
    model_name: str,
    yaml_path: Path,
    seed: int,
    train_args: Dict[str, Any],
) -> Tuple[Any, Any]:
    YOLO = _load_yolo()
    model = YOLO(model_name)

    args = dict(train_args)
    args.setdefault("seed", seed)
    args["data"] = str(yaml_path)

    results = model.train(**args)
    return results, model
