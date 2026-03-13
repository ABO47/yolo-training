from typing import List

from .trainer import _load_yolo


def validate_model(weight_path: str, data_yaml: str):
    YOLO = _load_yolo()
    model = YOLO(weight_path)
    return model.val(data=data_yaml, split="val", verbose=True)


def per_class_ap50(metrics, classes: List[str]) -> List[str]:
    lines = []
    for cid, name in enumerate(classes):
        try:
            ap = metrics.box.ap50[cid]
            flag = "OK " if ap >= 0.5 else "meh" if ap >= 0.25 else "low"
            lines.append(f"[{cid}] {name:<18} AP50={ap:.3f} ({flag})")
        except (IndexError, AttributeError):
            lines.append(f"[{cid}] {name:<18} AP50=N/A")
    return lines
