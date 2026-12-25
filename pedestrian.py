"""Pedestrian Guard: warns when a pedestrian will be in our lane as we reach them."""
import numpy as np

HALF_LANE = 1.3     # m, half-width of our path
MARGIN_S = 1.0      # s, safety margin around the crossing window
LOOKAHEAD_S = 4.0   # s, only warn this far ahead
SUSTAIN = 5         # consecutive updates needed (suppresses flicker)


def remove_riders(dets):
    """Drop 'person' boxes that are really riders on a motorcycle or bicycle."""
    bikes = [d for d in dets if d[5] in ("motorcycle", "bicycle")]

    def is_rider(p):
        for b in bikes:
            overlap = min(p[2], b[2]) - max(p[0], b[0])
            if overlap > 0.5 * (p[2] - p[0]) and b[1] < p[3] <= b[3] + 0.15 * (b[3] - b[1]):
                return True
        return False

    return [d for d in dets if not (d[5] == "person" and is_rider(d))]


def crossing_conflict(X, Z, vX, vZ):
    """Return seconds until we reach the pedestrian if it is a conflict, else None."""
    closing = -vZ
    if closing < 0.5:
        return None
    arrive = Z / closing
    if arrive > LOOKAHEAD_S:
        return None
    if abs(vX) < 0.3:                       # standing still
        return arrive if abs(X) <= HALF_LANE else None
    enter, leave = sorted(((-HALF_LANE - X) / vX, (HALF_LANE - X) / vX))
    return arrive if enter - MARGIN_S <= arrive <= leave + MARGIN_S else None


class PedestrianGuard:
    def __init__(self):
        self.streak, self.found = {}, {}

    def step(self, assessments, t):
        for a in assessments:
            if a.cls != "person" or not a.ready:
                continue
            eta = crossing_conflict(a.X, a.Z, a.vX, a.vZ)
            self.streak[a.tid] = self.streak.get(a.tid, 0) + 1 if eta is not None else 0
            if self.streak[a.tid] < SUSTAIN:
                continue
            a.risk, a.level, a.ctype = max(a.risk, 80.0), "DANGER", "PEDESTRIAN"
            a.ttc, a.will_collide = float(eta), True
            if a.tid not in self.found:     # one log entry per pedestrian
                self.found[a.tid] = dict(tid=a.tid, cls="person", event="PEDESTRIAN-CONFLICT",
                                         ctype="PEDESTRIAN", peak=a.risk, t=t, Z=a.Z,
                                         ttc=a.ttc, min_ttc=a.ttc)
            e = self.found[a.tid]
            e["min_ttc"] = min(e["min_ttc"], a.ttc)

    @property
    def events(self):
        return list(self.found.values())
