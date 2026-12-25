"""Frame-level brightness and sharpness checks for simple visibility feedback."""
from typing import Literal, TypedDict

import cv2
import numpy as np

LOW_LIGHT_BRIGHTNESS_THRESHOLD = 75.0
BLUR_LAPLACIAN_VARIANCE_THRESHOLD = 100.0
POOR_VISIBILITY_PERCENT_THRESHOLD = 10.0

VisibilityStatus = Literal["Good", "Poor", "Unavailable"]


class VisibilitySummary(TypedDict):
    status: VisibilityStatus
    analyzed_frames: int
    frame_interval_s: float | None
    low_light_percent: float | None
    low_light_times_s: list[float]
    blurry_percent: float | None
    blurry_times_s: list[float]


class VisibilityAnalyzer:
    def __init__(self, frame_interval_s: float | None = None):
        self.frame_interval_s = frame_interval_s
        self.analyzed_frames = 0
        self.low_light_times_s: list[float] = []
        self.blurry_times_s: list[float] = []

    def add_frame(self, frame: np.ndarray, time_s: float) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        self.analyzed_frames += 1
        if brightness < LOW_LIGHT_BRIGHTNESS_THRESHOLD:
            self.low_light_times_s.append(float(time_s))
        if blur_variance < BLUR_LAPLACIAN_VARIANCE_THRESHOLD:
            self.blurry_times_s.append(float(time_s))

    def summary(self) -> VisibilitySummary:
        interval = round(self.frame_interval_s, 4) if self.frame_interval_s is not None else None
        if not self.analyzed_frames:
            return {
                "status": "Unavailable",
                "analyzed_frames": 0,
                "frame_interval_s": interval,
                "low_light_percent": None,
                "low_light_times_s": [],
                "blurry_percent": None,
                "blurry_times_s": [],
            }

        low_light_percent = 100 * len(self.low_light_times_s) / self.analyzed_frames
        blurry_percent = 100 * len(self.blurry_times_s) / self.analyzed_frames
        status: VisibilityStatus = (
            "Poor"
            if max(low_light_percent, blurry_percent) >= POOR_VISIBILITY_PERCENT_THRESHOLD
            else "Good"
        )
        return {
            "status": status,
            "analyzed_frames": self.analyzed_frames,
            "frame_interval_s": interval,
            "low_light_percent": round(low_light_percent, 2),
            "low_light_times_s": [round(time_s, 3) for time_s in self.low_light_times_s],
            "blurry_percent": round(blurry_percent, 2),
            "blurry_times_s": [round(time_s, 3) for time_s in self.blurry_times_s],
        }
