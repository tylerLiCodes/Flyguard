"""ByteTrackLite — a dependency-free multi-object tracker.

A pragmatic subset of ByteTrack: greedy IoU association with high/low confidence
tiers, track birth/death hysteresis, and a per-track velocity estimate (px/frame)
used by the targeting solver for lead. For production aerial tracking, swap in
Ultralytics' built-in ByteTrack via ``model.track(...)``; this keeps the loop
self-contained and testable.
"""

from __future__ import annotations

from typing import Dict, List

from ..types import BBox, Detection, Track


class ByteTrackLite:
    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_age: int = 15,
        min_hits: int = 2,
        high_conf: float = 0.5,
    ):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.high_conf = high_conf
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    def _match(self, dets: List[Detection], track_ids: List[int]):
        """Greedy IoU matching. Returns (matches, unmatched_dets, unmatched_tracks)."""
        pairs = []
        for di, det in enumerate(dets):
            for ti in track_ids:
                iou = self._tracks[ti].bbox.iou(det.bbox)
                same_label = self._tracks[ti].label == det.label
                if iou >= self.iou_threshold and same_label:
                    pairs.append((iou, di, ti))
        pairs.sort(reverse=True)
        used_d, used_t, matches = set(), set(), []
        for iou, di, ti in pairs:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            matches.append((di, ti))
        unmatched_d = [i for i in range(len(dets)) if i not in used_d]
        unmatched_t = [t for t in track_ids if t not in used_t]
        return matches, unmatched_d, unmatched_t

    def update(self, detections: List[Detection]) -> List[Track]:
        # Age all tracks.
        for tr in self._tracks.values():
            tr.age += 1
            tr.time_since_update += 1

        high = [d for d in detections if d.confidence >= self.high_conf]
        low = [d for d in detections if d.confidence < self.high_conf]

        active = list(self._tracks.keys())
        # First associate high-confidence detections.
        m1, un_d1, un_t1 = self._match(high, active)
        for di, ti in m1:
            self._apply(ti, high[di])
        # Then low-confidence against remaining tracks (recover near-misses).
        m2, _un_d2, un_t2 = self._match(low, un_t1)
        for di, ti in m2:
            self._apply(ti, low[di])

        # Births from unmatched high-confidence detections.
        for di in un_d1:
            self._birth(high[di])

        # Deaths.
        dead = [tid for tid, tr in self._tracks.items() if tr.time_since_update > self.max_age]
        for tid in dead:
            del self._tracks[tid]

        return self.confirmed_tracks()

    def _apply(self, tid: int, det: Detection) -> None:
        tr = self._tracks[tid]
        ocx, ocy = tr.bbox.center()
        ncx, ncy = det.bbox.center()
        tr.velocity = (ncx - ocx, ncy - ocy)
        tr.bbox = det.bbox
        tr.confidence = det.confidence
        tr.hits += 1
        tr.time_since_update = 0

    def _birth(self, det: Detection) -> None:
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = Track(
            track_id=tid,
            bbox=det.bbox,
            label=det.label,
            confidence=det.confidence,
            age=1,
            hits=1,
            time_since_update=0,
        )

    def confirmed_tracks(self) -> List[Track]:
        return [
            tr
            for tr in self._tracks.values()
            if tr.hits >= self.min_hits and tr.time_since_update == 0
        ]

    def all_tracks(self) -> List[Track]:
        return list(self._tracks.values())
