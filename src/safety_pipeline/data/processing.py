from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple, TypedDict


class Sample(TypedDict, total=False):
    img: Path
    lbl: Path
    lines: List[str]
    classes: List[int]
    augment: bool


def parse_label_content(raw: str, num_classes: int) -> Tuple[List[str], Set[int]]:
    lines: List[str] = []
    classes_present: Set[int] = set()

    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            continue
        if cid < 0 or cid >= num_classes:
            continue
        if any(v < 0 or v > 1 for v in coords):
            continue
        lines.append(f"{cid} {' '.join(f'{v:.6f}' for v in coords)}")
        classes_present.add(cid)

    return lines, classes_present


def build_samples(pairs: Sequence[Tuple[Path, Path]], num_classes: int) -> Tuple[List[Sample], int]:
    converted: List[Sample] = []
    skipped = 0

    for img_path, lbl_path in pairs:
        try:
            raw = lbl_path.read_text().strip()
        except Exception:
            skipped += 1
            continue
        if not raw:
            skipped += 1
            continue

        lines, classes_present = parse_label_content(raw, num_classes)
        if not lines:
            skipped += 1
            continue

        converted.append(
            {"img": img_path, "lbl": lbl_path, "lines": lines, "classes": list(classes_present)}
        )

    return converted, skipped


def class_counts(dataset: Iterable[Sample]) -> Counter:
    counts = Counter()
    for item in dataset:
        for line in item["lines"]:
            counts[int(line.split()[0])] += 1
    return counts
