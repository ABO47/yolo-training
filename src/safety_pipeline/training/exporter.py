import shutil
from pathlib import Path
from typing import Optional

from .trainer import _load_yolo


def locate_best_weight(save_dir: Path) -> Optional[Path]:
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        return best

    runs_root = Path("runs")
    found = list(runs_root.rglob("best.pt"))
    if found:
        return sorted(found)[-1]
    return None


def copy_best(best_src: Path, export_dir: Path) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    dst = export_dir / "best.pt"
    shutil.copy2(best_src, dst)
    return dst


def export_to_onnx(best_src: Path, export_dir: Path) -> Optional[Path]:
    YOLO = _load_yolo()
    export_model = YOLO(str(best_src))
    export_model.export(
        format="onnx",
        imgsz=640,
        half=True,
        simplify=True,
        opset=17,
        dynamic=False,
    )
    onnx_path = best_src.with_suffix(".onnx")
    if onnx_path.exists():
        dst = export_dir / onnx_path.name
        shutil.copy2(onnx_path, dst)
        return dst
    return None
