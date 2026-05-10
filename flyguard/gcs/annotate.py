"""Render an annotated JPEG from the engine's latest frame + snapshot.

Boxes are colored by class; the active target is highlighted; the no-fire state
(person in frame / E-STOP) is banner-overlaid. Falls back to a placeholder image
if OpenCV is unavailable so the GCS still serves a frame.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

_COLORS = {
    "horn_fly": (40, 40, 220),    # red (BGR)
    "cattle": (90, 200, 90),      # green
    "person": (40, 220, 220),     # yellow
    "other_insect": (200, 150, 80),
}


def annotate_jpeg(frame, snapshot, quality: int = 70) -> bytes:
    try:
        import cv2  # type: ignore
    except ImportError:  # pragma: no cover
        return _placeholder_jpeg()

    if frame is None or frame.image is None:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
    else:
        img = frame.image.copy()

    target_id = snapshot.target_track_id if snapshot else None
    for tr in (snapshot.tracks if snapshot else []):
        x1, y1, x2, y2 = [int(v) for v in tr["bbox"]]
        color = _COLORS.get(tr["label"], (200, 200, 200))
        thick = 2 if tr["id"] == target_id else 1
        # Enlarge tiny fly boxes so they're visible.
        if tr["label"] == "horn_fly":
            x1, y1, x2, y2 = x1 - 4, y1 - 4, x2 + 4, y2 + 4
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        if tr["id"] == target_id:
            cv2.drawMarker(img, ((x1 + x2) // 2, (y1 + y2) // 2), (255, 0, 255),
                           cv2.MARKER_CROSS, 18, 2)

    # HUD banner.
    state = snapshot.state if snapshot else "?"
    fire = snapshot.fire_state if snapshot else "?"
    kills = snapshot.kills if snapshot else 0
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, f"{state} | fire:{fire} | kills:{kills}", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if snapshot and snapshot.estop:
        _banner(cv2, img, "E-STOP", (0, 0, 255))
    elif snapshot and snapshot.interlocks.get("no_protected_in_frame") is False:
        _banner(cv2, img, "PERSON IN FRAME - FIRING INHIBITED", (0, 165, 255))

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else _placeholder_jpeg()


def _banner(cv2, img, text, color) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, h - 30), (w, h), color, -1)
    cv2.putText(img, text, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def _placeholder_jpeg() -> bytes:  # pragma: no cover
    # 1x1 black JPEG.
    return bytes.fromhex(
        "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707"
        "07090908120c0e0d0e0b1011131817170f111511190c0d0e0b0a0a13"
    )
