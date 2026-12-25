import cv2
import numpy as np

from visibility import VisibilityAnalyzer


def sharp_frame():
    pattern = (np.indices((128, 128)).sum(axis=0) // 8 % 2 * 255).astype(np.uint8)
    return cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)


def test_visibility_percentages_and_affected_times():
    normal = sharp_frame()
    dark = cv2.convertScaleAbs(normal, alpha=0.25, beta=0)
    blurred = cv2.GaussianBlur(normal, (31, 31), 0)
    analyzer = VisibilityAnalyzer(frame_interval_s=0.5)

    analyzer.add_frame(normal, 0.0)
    analyzer.add_frame(dark, 0.5)
    analyzer.add_frame(blurred, 1.0)

    assert analyzer.summary() == {
        "status": "Poor",
        "analyzed_frames": 3,
        "frame_interval_s": 0.5,
        "low_light_percent": 33.33,
        "low_light_times_s": [0.5],
        "blurry_percent": 33.33,
        "blurry_times_s": [1.0],
    }


def test_clear_frames_are_good_and_empty_input_is_unavailable():
    analyzer = VisibilityAnalyzer()
    analyzer.add_frame(sharp_frame(), 1.25)
    assert analyzer.summary()["status"] == "Good"

    empty = VisibilityAnalyzer().summary()
    assert empty["status"] == "Unavailable"
    assert empty["low_light_percent"] is None
    assert empty["blurry_percent"] is None
