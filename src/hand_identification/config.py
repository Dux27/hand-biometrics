"""Everything that tunes the system. "Palm lengths" are multiples of the distance
from the wrist to the middle finger knuckle, so they do not depend on image size."""

import numpy as np

# Capture
REGISTRATION_SAMPLES = 30
SCAN_SAMPLES = 5
CAPTURE_PAUSE = 0.5      # seconds between collected frames
JPEG_QUALITY = 0.9       # frames sent by the browser
MAX_IMAGE_SIDE = 1024    # larger images are scaled down before analysis

# Hand outline, in palm lengths
WRIST_CUT = 0.15         # outline ends this far past the wrist landmark
CROP_MARGIN = 1.0        # the segmenter sees the hand plus this margin
SKELETON_REACH = 0.2     # outline pixels farther than this from the skeleton are dropped
FINGER_REACH = 0.25      # longest half width searched across a finger
PALM_REACH = 0.8         # longest half width searched across the palm

# Pose checks: frames failing any of these are not used
MIN_STRAIGHTNESS = 0.90  # knuckle-to-tip distance / length along the finger bones
MIN_SPREAD = 15.0        # degrees between index and pinky
MAX_TILT = 0.30          # depth difference of index and pinky knuckles, in palm lengths
MIN_HAND_SIZE = 0.20     # palm length / shorter image side
MIN_BORDER_MARGIN = 0.02  # gap between the hand and the image border / shorter image side

# Measurement sanity checks
MIN_PALM_PIXELS = 20
MAX_FEATURE = 5.0        # in palm lengths

# Matching. FEATURE_SPREAD is the typical difference of each feature between photos
# of the same person in a good pose, measured on the 11k Hands dataset; scores are
# root mean square differences in these units.
FEATURE_SPREAD = np.array([
    0.0109, 0.0152, 0.0213, 0.0279, 0.0063, 0.0145, 0.0209, 0.0267, 0.0132, 0.0200,
    0.0258, 0.0044, 0.0133, 0.0197, 0.0250, 0.0091, 0.0164, 0.0207, 0.0243,
    0.0282, 0.0129, 0.0076, 0.0125, 0.0081, 0.0159, 0.0124, 0.0111, 0.0096, 0.0574, 0.0128,
])
MAX_FEATURE_DIFFERENCE = 10.0  # one outlying feature counts at most this many spreads
THRESHOLD = 1.5          # equal false accept and false reject rate on 11k Hands
AMBIGUOUS_GAP = 0.15     # identification: two best scores closer than this are ambiguous

# Web
HOST = "127.0.0.1"
PORT = 5000
CONTOUR_POINTS = 200     # outline points sent to the browser for drawing
