"""Detector, tracker, targeting, and protected-mask tests."""

import math

from flyguard.config import DetectorConfig, SafetyConfig
from flyguard.perception import ByteTrackLite, ProtectedMask, TargetingSolver, build_detector
from flyguard.perception.detector import MockDetector
from flyguard.types import BBox, Detection, Frame, Track


def test_mock_detector_reads_groundtruth():
    cfg = DetectorConfig(backend="mock")
    det = MockDetector(cfg, jitter_px=0.0)
    frame = Frame(timestamp=0, index=0, width=640, height=480, meta={
        "detections": [
            {"label": "horn_fly", "bbox": (10, 10, 16, 16), "confidence": 0.8},
            {"label": "cattle", "bbox": (100, 100, 200, 180), "confidence": 0.95},
            {"label": "unknown_thing", "bbox": (0, 0, 5, 5), "confidence": 0.9},
        ]
    })
    dets = det.detect(frame)
    labels = sorted(d.label for d in dets)
    assert labels == ["cattle", "horn_fly"]  # unknown class dropped


def test_tracker_assigns_stable_ids():
    tr = ByteTrackLite(iou_threshold=0.1, min_hits=1, max_age=5)
    for i in range(4):
        dets = [Detection(BBox(10 + i, 10, 20 + i, 20), "horn_fly", 0.9)]
        tracks = tr.update(dets)
    assert len(tracks) == 1
    assert tracks[0].hits >= 3
    assert tracks[0].velocity[0] > 0  # moving right


def test_targeting_center_is_zero_angle():
    solver = TargetingSolver(fx=900, fy=900, cx=320, cy=240)
    pan, tilt = solver.pixel_to_angles(320, 240)
    assert abs(pan) < 1e-6 and abs(tilt) < 1e-6


def test_targeting_right_is_positive_pan():
    solver = TargetingSolver(fx=900, fy=900, cx=320, cy=240)
    pan, _ = solver.pixel_to_angles(620, 240)
    assert pan > 0


def test_estimate_range_uses_altitude():
    solver = TargetingSolver(fx=900, fy=900, cx=320, cy=240)
    tr = Track(track_id=1, bbox=BBox(316, 236, 324, 244), label="horn_fly", confidence=0.9)
    rng = solver.estimate_range(tr, altitude_m=5.0)
    assert 4.9 <= rng <= 5.2
    assert solver.estimate_range(tr, altitude_m=None) is None


def test_protected_person_inhibits():
    pm = ProtectedMask(SafetyConfig())
    tracks = [
        Track(1, BBox(10, 10, 16, 16), "horn_fly", 0.9),
        Track(2, BBox(100, 100, 140, 300), "person", 0.95),
    ]
    assert pm.person_present(tracks)


def test_target_near_cattle_eye_unsafe():
    pm = ProtectedMask(SafetyConfig(cattle_eye_exclusion_px=20))
    cattle = Track(2, BBox(100, 100, 300, 260), "cattle", 0.95)
    # Fly in the head band (top of the cattle box).
    fly_head = Track(1, BBox(195, 105, 205, 115), "horn_fly", 0.9)
    _, clear_eye, _ = pm.is_target_safe(fly_head, [fly_head, cattle])
    assert not clear_eye
    # Fly low on the body -> clear of head zone.
    fly_body = Track(3, BBox(195, 245, 205, 255), "horn_fly", 0.9)
    _, clear_eye2, _ = pm.is_target_safe(fly_body, [fly_body, cattle])
    assert clear_eye2


def test_build_detector_factory():
    assert isinstance(build_detector(DetectorConfig(backend="mock")), MockDetector)
