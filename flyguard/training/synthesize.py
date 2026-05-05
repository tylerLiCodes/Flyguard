"""Bootstrap a labeled YOLO dataset by domain-randomized synthesis.

Lets ``flyguard train`` run end-to-end without any hand-labeled data: we
composite cattle, horn flies, optional people, and decoy ``other_insect``\\ s
onto randomized pasture backgrounds and emit perfectly-aligned YOLO labels.

This is a *bootstrap* — it gets the pipeline working and gives the model a prior.
For field accuracy, replace/augment with real labeled imagery (drop YOLO-format
data into the same layout) and retrain. See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import pathlib
from typing import List, Tuple

import numpy as np

from ..sim.fly_injector import SceneSimulator
from .dataset import CLASS_TO_ID, ensure_layout, to_yolo_line, write_data_yaml


def _pasture(width: int, height: int, rng) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    base = rng.integers([30, 90, 35], [55, 150, 70], size=3)  # BGR green-ish
    img[..., 0], img[..., 1], img[..., 2] = base[0], base[1], base[2]
    noise = rng.integers(-18, 18, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # A few dirt patches for texture.
    for _ in range(rng.integers(0, 5)):
        x = int(rng.integers(0, width)); y = int(rng.integers(0, height))
        r = int(rng.integers(10, 60))
        x0, x1 = max(0, x - r), min(width, x + r)
        y0, y1 = max(0, y - r), min(height, y + r)
        img[y0:y1, x0:x1] = (40, 70, 90)
    return img


def _add_other_insects(img, rng, count: int) -> List[Tuple[float, float, float, float]]:
    """Decoy insects (bees/houseflies): slightly larger / lighter than horn flies."""
    h, w = img.shape[:2]
    boxes = []
    for _ in range(count):
        x = float(rng.integers(0, w)); y = float(rng.integers(0, h))
        r = float(rng.uniform(4, 7))
        x1, y1, x2, y2 = x - r, y - r, x + r, y + r
        ix1, iy1, ix2, iy2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
        if ix2 > ix1 and iy2 > iy1:
            img[iy1:iy2, ix1:ix2] = (60, 90, 110)  # brownish, distinct from dark fly
        boxes.append((x1, y1, x2, y2))
    return boxes


def synthesize_dataset(
    out_dir: str | pathlib.Path,
    n_train: int = 200,
    n_val: int = 40,
    width: int = 640,
    height: int = 480,
    seed: int = 0,
) -> pathlib.Path:
    """Generate a synthetic YOLO dataset. Returns the data.yaml path."""
    try:
        import cv2  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "opencv is required to synthesize images. pip install 'flyguard[vision]'"
        ) from e

    root = pathlib.Path(out_dir)
    ensure_layout(root)
    rng = np.random.default_rng(seed)

    def gen_split(split: str, n: int) -> None:
        for i in range(n):
            s = int(rng.integers(0, 2**31 - 1))
            srng = np.random.default_rng(s)
            img = _pasture(width, height, srng)
            scene = SceneSimulator(
                width,
                height,
                n_cattle=int(srng.integers(1, 4)),
                n_flies=int(srng.integers(3, 13)),
                seed=s,
            )
            if srng.random() < 0.15:
                scene.add_person(
                    float(srng.uniform(width * 0.2, width * 0.8)),
                    float(srng.uniform(height * 0.2, height * 0.8)),
                )
            meta = scene.inject(img, 0)
            lines: List[str] = []
            for d in meta["detections"]:
                cls_id = CLASS_TO_ID.get(d["label"])
                if cls_id is None:
                    continue
                x1, y1, x2, y2 = d["bbox"]
                lines.append(to_yolo_line(cls_id, x1, y1, x2, y2, width, height))
            # Decoy insects.
            for (x1, y1, x2, y2) in _add_other_insects(img, srng, int(srng.integers(0, 5))):
                lines.append(to_yolo_line(CLASS_TO_ID["other_insect"], x1, y1, x2, y2, width, height))

            stem = f"{split}_{i:05d}"
            cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), img)
            (root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

    gen_split("train", n_train)
    gen_split("val", n_val)
    return write_data_yaml(root)
