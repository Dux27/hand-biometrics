import numpy as np

from hand_identification.geometry import SKELETON_FEATURES, palm_length

# Typical difference of each feature between photos of the same person in a good
# pose, measured on the 11k Hands dataset. Scores are expressed in these units.
FEATURE_SPREAD = np.array([
    0.0109, 0.0152, 0.0213, 0.0279, 0.0063, 0.0145, 0.0209, 0.0267, 0.0132, 0.0200,
    0.0258, 0.0044, 0.0133, 0.0197, 0.0250, 0.0091, 0.0164, 0.0207, 0.0243,
    0.0282, 0.0129, 0.0076, 0.0125, 0.0081, 0.0159, 0.0124, 0.0111, 0.0096, 0.0574, 0.0128,
])
FEATURE_COUNT = len(FEATURE_SPREAD)
THRESHOLD = 1.5  # equal false accept and false reject rate on 11k Hands
AMBIGUOUS_GAP = 0.15
REGISTRATION_SAMPLES = 30
SCAN_SAMPLES = 5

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
    return (palm_length(geometry.landmarks) >= 20
            and np.isfinite(features).all()
            and (features <= 5).all()
            and (features[SKELETON_FEATURES:] > 0).all())


def is_current(template):
    return len(template) == FEATURE_COUNT


def match_score(samples, template):
    difference = (np.median(samples, axis=0) - template) / FEATURE_SPREAD
    return float(np.sqrt(np.mean(np.minimum(difference**2, 100))))


def identify(samples, users):
    """Scores of all current templates, best first, and match / ambiguous / no_match."""
    scores = sorted((match_score(samples, template), name) for name, template in users if is_current(template))
    if not scores or scores[0][0] >= THRESHOLD:
        return scores, "no_match"
    if len(scores) > 1 and scores[1][0] - scores[0][0] < AMBIGUOUS_GAP:
        return scores, "ambiguous"
    return scores, "match"
