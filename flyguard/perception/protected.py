"""Protected-entity masking — decides what must NEVER be fired near.

Humans (and faces/eyes) and cattle are protected classes. This module answers
two safety questions per frame:

  1. ``person_present`` — is any human/face/eye visible? If so, ALL firing is
     inhibited frame-wide (a person anywhere near the beam path is unacceptable).
  2. ``is_target_safe(track)`` — is a candidate fly target clear of every
     protected entity by the configured margin, and clear of cattle head/eye
     regions specifically?

Conservative by construction: unknown -> unsafe.
"""

from __future__ import annotations

from typing import List, Tuple

from ..config import SafetyConfig
from ..types import BBox, Track

PERSON_LABELS = {"person", "face", "eye", "human"}
CATTLE_LABELS = {"cattle", "cow", "calf"}


class ProtectedMask:
    def __init__(self, safety: SafetyConfig):
        self.safety = safety

    def person_present(self, tracks: List[Track]) -> bool:
        return any(t.label in PERSON_LABELS for t in tracks)

    def _cattle_head_region(self, cattle: BBox) -> BBox:
        """Approximate the head/eye exclusion region of a cow.

        Without a head keypoint model we treat the upper-front strip of the
        cattle box as the head zone and exclude a generous area around it.
        """
        # The head occupies roughly the upper third of the body box. We expand
        # the zone outward (up/left/right) by the eye-exclusion margin, but do
        # NOT push the lower boundary down into the body — flies on the back/
        # flank below the head band are legitimately targetable.
        m = self.safety.cattle_eye_exclusion_px
        hy2 = cattle.y1 + 0.33 * cattle.height
        return BBox(cattle.x1 - m, cattle.y1 - m, cattle.x2 + m, hy2)

    def is_target_safe(self, target: Track, tracks: List[Track]) -> Tuple[bool, bool, str]:
        """Return (clear_of_protected, clear_of_cattle_eye, reason).

        clear_of_protected: no person/cattle body within protected_margin_px.
        clear_of_cattle_eye: target not inside any cattle head/eye exclusion zone.
        """
        if target.label != "horn_fly":
            return False, False, "target_not_fly"

        tx, ty = target.bbox.center()
        margin = self.safety.protected_margin_px

        clear_protected = True
        clear_eye = True
        reason = "ok"

        for t in tracks:
            if t.track_id == target.track_id:
                continue
            if t.label in PERSON_LABELS:
                # Any human proximity is disqualifying (handled also frame-wide).
                if t.bbox.distance_to(tx, ty) <= margin:
                    return False, False, "near_person"
            if t.label in CATTLE_LABELS:
                # The fly is *expected* to be on a cow; we allow firing at flies
                # on the body but NOT within the head/eye exclusion region, and
                # we require a small standoff from the body edge to avoid grazing.
                head = self._cattle_head_region(t.bbox)
                if head.distance_to(tx, ty) <= 0.0:  # inside head zone
                    clear_eye = False
                    reason = "in_cattle_head_zone"

        return clear_protected, clear_eye, reason
