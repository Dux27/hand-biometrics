import numpy as np

from hand_identification import config
from hand_identification.geometry import SKELETON_FEATURES, palm_length

FEATURE_COUNT = len(config.FEATURE_SPREAD)

POSE_HINTS = {
    "straight": "Wyprostuj palce.",
    "spread": "Rozsuń palce.",
    "tilt": "Ustaw dłoń płasko, przodem do kamery.",
    "size": "Przybliż dłoń do kamery.",
    "margin": "Cała dłoń musi być w kadrze.",
}


def check_frame(geometry):
    """Features of a well posed hand (or None) and hints for the user."""
    if geometry is None:
        return None, ["Nie widać dłoni."]
    hints = [POSE_HINTS[problem] for problem in geometry.pose_problems()]
    if not hints and not measured(geometry):
        hints = ["Nie udało się zmierzyć dłoni. Popraw ułożenie."]
    return (None if hints else geometry.features), hints


def measured(geometry):
    features = geometry.features
    return (palm_length(geometry.landmarks) >= config.MIN_PALM_PIXELS
            and np.isfinite(features).all()
            and (features <= config.MAX_FEATURE).all()
            and (features[SKELETON_FEATURES:] > 0).all())


def is_current(template):
    return len(template) == FEATURE_COUNT


def match_score(samples, template):
    difference = (np.median(samples, axis=0) - template) / config.FEATURE_SPREAD
    difference = np.minimum(np.abs(difference), config.MAX_FEATURE_DIFFERENCE)
    return float(np.sqrt(np.mean(difference**2)))


def identify(samples, users):
    """Scores of all current templates, best first, and match / ambiguous / no_match."""
    scores = sorted((match_score(samples, template), name) for name, template in users if is_current(template))
    if not scores or scores[0][0] >= config.THRESHOLD:
        return scores, "no_match"
    if len(scores) > 1 and scores[1][0] - scores[0][0] < config.AMBIGUOUS_GAP:
        return scores, "ambiguous"
    return scores, "match"
