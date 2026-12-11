"""Keyword baseline used when the DeBERTa checkpoint is not on disk.

The transformer path uses CUDA when a checkpoint exists and a GPU is visible.
This function always runs on CPU and only looks at the words in the tweet.
"""

_FAKE = (
    "hoax",
    "fake",
    "doctored",
    "photoshop",
    "staged",
    "not real",
    "old photo",
    "miscaption",
    "misleading",
    "fabricated",
)
_REAL = (
    "official",
    "confirmed",
    "usgs",
    "ndma",
    "evacuated",
    "measured",
    "authorities",
    "reported",
    "magnitude",
)


def predict_text(text):
    lowered = (text or "").lower()
    fake_hits = sum(1 for cue in _FAKE if cue in lowered)
    real_hits = sum(1 for cue in _REAL if cue in lowered)
    if fake_hits == 0 and real_hits == 0:
        return "real", 0.5
    if fake_hits > real_hits:
        confidence = min(0.95, 0.55 + 0.1 * fake_hits)
        return "fake", confidence
    confidence = min(0.95, 0.55 + 0.1 * real_hits)
    return "real", confidence
