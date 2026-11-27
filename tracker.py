"""Line-crossing counter for a smart fridge door camera.

Pure Python, no dependencies. Feed it the detections of each frame and it
keeps a net count per product class:

    item centre moves left  -> right across the line : +1  (taken out)
    item centre moves right -> left  across the line : -1  (put back)

Matching between frames is nearest-centroid within the same class.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Detection:
    cls: str      # class name, e.g. "pepsi"
    cx: float     # box centre x (pixels)
    cy: float     # box centre y (pixels)


class LineCounter:
    def __init__(self, line_x: float, max_dist: float = 120.0, max_missed: int = 5):
        self.line_x = line_x          # vertical counting line
        self.max_dist = max_dist      # max movement between frames for the same item
        self.max_missed = max_missed  # frames an item may vanish before it is dropped
        self._tracks: dict[int, dict] = {}
        self._next_id = 0
        self.taken = defaultdict(int)     # crossings left -> right, per class
        self.returned = defaultdict(int)  # crossings right -> left, per class

    def update(self, detections: list[Detection]) -> list[tuple[int, str, int]]:
        """Process one frame. Returns the events of this frame as
        (track_id, class, +1 or -1)."""
        events = []
        used = set()
        for det in detections:
            best_id, best_dist = None, self.max_dist
            for tid, tr in self._tracks.items():
                if tid in used or tr["cls"] != det.cls:
                    continue
                dist = math.hypot(det.cx - tr["cx"], det.cy - tr["cy"])
                if dist < best_dist:
                    best_id, best_dist = tid, dist
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            else:
                prev_cx = self._tracks[best_id]["cx"]
                if prev_cx < self.line_x <= det.cx:
                    self.taken[det.cls] += 1
                    events.append((best_id, det.cls, +1))
                elif det.cx < self.line_x <= prev_cx:
                    self.returned[det.cls] += 1
                    events.append((best_id, det.cls, -1))
            self._tracks[best_id] = {"cls": det.cls, "cx": det.cx, "cy": det.cy, "missed": 0}
            used.add(best_id)
        # age out tracks that were not seen in this frame
        for tid in list(self._tracks):
            if tid not in used:
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.max_missed:
                    del self._tracks[tid]
        return events

    def net(self) -> dict[str, int]:
        """Net items removed per class (taken - returned)."""
        classes = set(self.taken) | set(self.returned)
        return {c: self.taken[c] - self.returned[c] for c in sorted(classes)}
