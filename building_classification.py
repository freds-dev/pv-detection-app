import numpy as np


def classify_building_pixels(probabilities):
    """Classify a building from its masked pixel probabilities."""
    valid_pixels = probabilities[np.isfinite(probabilities)]
    valid_pixel_count = valid_pixels.size
    pv_pixel_count = int(np.count_nonzero(valid_pixels > 0.5))
    return {
        "is_pv": 10 * pv_pixel_count >= valid_pixel_count > 0,
        "score": pv_pixel_count / valid_pixel_count if valid_pixel_count else 0.0,
        "pv_pixel_count": pv_pixel_count,
        "valid_pixel_count": valid_pixel_count,
    }
