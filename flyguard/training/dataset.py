"""YOLO-format dataset schema + helpers.

Flyguard's class space (index order is the model's class IDs):

    0 horn_fly       <- the ONLY targetable class
    1 cattle         <- protected
    2 person         <- protected (firing inhibited frame-wide if present)
    3 other_insect   <- explicitly NOT a horn fly (reduces false positives)

Layout (Ultralytics standard):

    <root>/images/{train,val}/*.jpg
    <root>/labels/{train,val}/*.txt    # one line: <cls> <cx> <cy> <w> <h> (normalized)
    <root>/data.yaml
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import List

CLASSES: List[str] = ["horn_fly", "cattle", "person", "other_insect"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


@dataclass
class DatasetSpec:
    root: pathlib.Path
    classes: List[str]

    @property
    def data_yaml(self) -> pathlib.Path:
        return self.root / "data.yaml"


def to_yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def write_data_yaml(root: pathlib.Path, classes: List[str] = CLASSES) -> pathlib.Path:
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    content = (
        f"path: {root.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n{names}\n"
    )
    path = root / "data.yaml"
    path.write_text(content)
    return path


def ensure_layout(root: pathlib.Path) -> None:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
