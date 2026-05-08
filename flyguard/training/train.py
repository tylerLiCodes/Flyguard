"""Train the Flyguard YOLOv11 detector (Ultralytics).

Small-object friendly defaults: high input resolution, mosaic + copy-paste
augmentation (great for tiny flies), and a conservative LR. Horn flies are a
few pixels across, so resolution and augmentation matter more than depth.
"""

from __future__ import annotations

import pathlib
from typing import Optional


def train_model(
    data_yaml: str | pathlib.Path,
    base_model: str = "yolo11n.pt",
    epochs: int = 50,
    imgsz: int = 1280,
    batch: int = 8,
    project: str = "runs/flyguard",
    name: str = "train",
    device: Optional[str] = None,
):
    """Train and return the path to the best weights (.pt)."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "Ultralytics is required to train. pip install 'flyguard[ml]'."
        ) from e

    model = YOLO(base_model)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        device=device,
        # Augmentation tuned for tiny objects.
        mosaic=1.0,
        copy_paste=0.3,
        scale=0.5,
        translate=0.1,
        fliplr=0.5,
        flipud=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        patience=20,
        verbose=True,
    )
    # Use the trainer's actual save_dir (Ultralytics may nest under its global
    # runs_dir, so the project/name guess can be wrong).
    save_dir = pathlib.Path(getattr(model.trainer, "save_dir", pathlib.Path(project) / name))
    best = save_dir / "weights" / "best.pt"
    return best
