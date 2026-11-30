"""Hand geometry from two ready MediaPipe models: the hand landmarker gives the
skeleton, the interactive segmenter (prompted with the palm centre) gives the
contour. From both: the largest circle that fits inside the palm."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LANDMARKER_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
SEGMENTER_PATH = PROJECT_ROOT / "models" / "magic_touch.tflite"
PALM = [0, 1, 5, 9, 13, 17]
WRIST_SHIFT = 0.15  # wrist cut: this share of |lm0 -> lm9| past lm0, as in the dataset masks
CROP_MARGIN = 1.0   # segment a crop this many |lm0 -> lm9| around the landmarks
REACH = 0.2         # keep only pixels within this many |lm0 -> lm9| of the skeleton and palm
ROTATIONS = [None, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]
# Finger widths are measured across the middle of these bones: thumb, then the
# proximal and middle phalanges of index to pinky.
WIDTH_SEGMENTS = [(2, 3), (5, 6), (6, 7), (9, 10), (10, 11), (13, 14), (14, 15), (17, 18), (18, 19)]
SEGMENT_FINGER = [0, 1, 1, 2, 2, 3, 3, 4, 4]
SKELETON_FEATURES = 19
MAX_SIDE = 1024  # larger images are analysed downscaled: all features are ratios
FINGER_REACH = 0.25  # search this many palm lengths each side of the bone (stops at touching fingers)
PALM_REACH = 0.8
FINGERS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
# Pose checks: a frame is used only when every measurement is within its limit.
POSE_LIMITS = {
    "straight": 0.90,  # min over fingers of |knuckle -> tip| / length along the bones
    "spread": 15.0,    # degrees between the index and the pinky
    "tilt": 0.30,      # depth difference index knuckle - pinky knuckle / palm length
    "size": 0.20,      # palm length / shorter image side
    "margin": 0.02,    # landmarks' distance to the image border / shorter image side
}
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

vision = mp.tasks.vision
RegionOfInterest = vision.InteractiveSegmenterRegionOfInterest


@dataclass
class HandGeometry:
    landmarks: np.ndarray  # 21 x 2, pixels
    contour: np.ndarray    # N x 2, pixels
    palm_center: tuple
    palm_radius: float
    features: np.ndarray   # SKELETON_FEATURES skeleton features, then contour features
    pose: dict             # measurements checked against POSE_LIMITS

    def pose_problems(self):
        """Names of the POSE_LIMITS this frame fails."""
        too_high = {"tilt"}
        return [name for name, limit in POSE_LIMITS.items()
                if (self.pose[name] > limit if name in too_high else self.pose[name] < limit)]


def skeleton_features(points):
    """Wrist-to-landmark distances / palm length, as in cli.landmarks_features."""
    return np.delete(np.linalg.norm(points[1:] - points[0], axis=1) / palm_length(points), 8)


def contour_features(mask, points, palm_radius):
    """Finger widths, palm width and palm circle radius / palm length."""
    size = palm_length(points)
    middles = np.array([(points[a] + points[b]) / 2 for a, b in WIDTH_SEGMENTS])
    widths = []
    for (a, b), middle, finger in zip(WIDTH_SEGMENTS, middles, SEGMENT_FINGER):
        # Touching fingers have no gap in the mask: stop halfway to the nearest other finger.
        others = middles[np.array(SEGMENT_FINGER) != finger]
        reach = min(FINGER_REACH * size, np.linalg.norm(others - middle, axis=1).min() / 2)
        widths.append(width_across(mask, middle, points[b] - points[a], reach))
    palm = width_across(mask, (points[5] + points[17]) / 2, points[9] - points[0], PALM_REACH * size)
    return np.array([*widths, palm, palm_radius]) / size


class GeometryAnalyzer:
    def __init__(self, rotations=True):
        self.rotations = ROTATIONS if rotations else ROTATIONS[:1]
        self.landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
                num_hands=1,
            )
        )
        self.segmenter = vision.InteractiveSegmenter.create_from_options(
            vision.InteractiveSegmenterOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(SEGMENTER_PATH)),
                output_category_mask=True,
            )
        )

    def __call__(self, image_bgr):
        """HandGeometry in the image's pixels, or None when no hand is found."""
        scale = min(1.0, MAX_SIDE / max(image_bgr.shape[:2]))
        if scale < 1:
            image_bgr = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = image_bgr.shape[:2]
        found = self.landmarks(image_bgr)
        if found is None:
            return None
        points, depth = found

        hand = largest_blob(self.segment(image_bgr, points) & finger_side(points, (h, w)))
        if hand is None:
            return None
        contours, _ = cv2.findContours(hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)[:, 0]

        palm = np.zeros_like(hand)
        cv2.fillPoly(palm, [cv2.convexHull(points[PALM].astype(np.int32))], 1)
        distance = cv2.distanceTransform(hand, cv2.DIST_L2, 5) * palm
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        radius = float(distance[y, x])

        features = np.concatenate([skeleton_features(points), contour_features(hand, points, radius)])
        contour = np.round(contour / scale).astype(np.int32)
        return HandGeometry(points / scale, contour, (round(x / scale), round(y / scale)),
                            radius / scale, features, measure_pose(points, depth, (h, w)))

    def landmarks(self, image_bgr):
        """(21 x 2 pixel points, 21 depths in pixels) or None. Rotated copies are
        tried too: the landmarker often misses hands that point down."""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        for rotation in self.rotations:
            turned = rgb if rotation is None else cv2.rotate(rgb, rotation)
            result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=turned))
            if result.hand_landmarks:
                u, v, z = np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]]).T
                turned_width = turned.shape[1]  # MediaPipe scales depth like x
                return np.column_stack(unrotate(u, v, rotation)) * (w, h), z * turned_width
        return None

    def segment(self, image_bgr, points):
        """Segmenter prompted with the palm centre, on a crop around the hand,
        limited to pixels near the skeleton (the segmenter can spill into the scene,
        mostly between the fingers)."""
        h, w = image_bgr.shape[:2]
        size = np.linalg.norm(points[9] - points[0])
        x0, y0 = np.maximum(points.min(axis=0) - CROP_MARGIN * size, 0).astype(int)
        x1, y1 = np.minimum(points.max(axis=0) + CROP_MARGIN * size, (w, h)).astype(int)
        crop = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

        center = points[PALM].mean(axis=0) - (x0, y0)
        keypoint = mp.tasks.components.containers.keypoint.NormalizedKeypoint(
            center[0] / (x1 - x0), center[1] / (y1 - y0))
        roi = RegionOfInterest(format=RegionOfInterest.Format.KEYPOINT, keypoint=keypoint)
        result = self.segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), roi)

        selected = np.zeros((h, w), bool)
        selected[y0:y1, x0:x1] = result.category_mask.numpy_view() == 0  # 0 = selected object
        return selected & near_skeleton(points, (h, w), size)


def near_skeleton(points, shape, size):
    """Palm (down to the wrist cut) and finger bones, widened by REACH."""
    region = np.zeros(shape, np.uint8)
    wrist = points[0] - WRIST_SHIFT * (points[9] - points[0])
    cv2.fillPoly(region, [cv2.convexHull(np.vstack([points[PALM], wrist]).astype(np.int32))], 1)
    for a, b in CONNECTIONS:
        cv2.line(region, tuple(points[a].astype(int)), tuple(points[b].astype(int)), 1)
    radius = max(1, round(REACH * size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(region, kernel).astype(bool)


def unrotate(u, v, rotation):
    """Normalized coordinates in a rotated image -> in the original image."""
    if rotation == cv2.ROTATE_180:
        return 1 - u, 1 - v
    if rotation == cv2.ROTATE_90_CLOCKWISE:
        return v, 1 - u
    if rotation == cv2.ROTATE_90_COUNTERCLOCKWISE:
        return 1 - v, u
    return u, v


def finger_side(points, shape):
    """Pixels on the finger side of a line across the wrist."""
    axis = points[9] - points[0]
    cut = points[0] - WRIST_SHIFT * axis
    ys, xs = np.mgrid[:shape[0], :shape[1]]
    return (xs - cut[0]) * axis[0] + (ys - cut[1]) * axis[1] > 0


def measure_pose(points, depth, shape):
    size = palm_length(points)
    straight = min(np.linalg.norm(points[tip] - points[base])
                   / sum(np.linalg.norm(points[b] - points[a]) for a, b in zip(chain, chain[1:]))
                   for chain in FINGERS for base, tip in [(chain[0], chain[-1])])
    index, pinky = points[8] - points[5], points[20] - points[17]
    cosine = index @ pinky / (np.linalg.norm(index) * np.linalg.norm(pinky))
    h, w = shape
    margin = min(points[:, 0].min(), points[:, 1].min(), w - points[:, 0].max(), h - points[:, 1].max())
    return {
        "straight": float(straight),
        "spread": float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        "tilt": float(abs(depth[5] - depth[17]) / size),
        "size": float(size / min(h, w)),
        "margin": float(margin / min(h, w)),
    }


def palm_length(points):
    return np.linalg.norm(points[9] - points[0])


def width_across(mask, point, direction, reach):
    """Length of the run of mask pixels through `point`, perpendicular to `direction`."""
    h, w = mask.shape
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    reach = int(round(reach))
    steps = np.arange(-reach, reach + 1)
    xs = np.round(point[0] + steps * normal[0]).astype(int)
    ys = np.round(point[1] + steps * normal[1]).astype(int)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    inside = np.zeros(len(steps), bool)
    inside[valid] = mask[ys[valid], xs[valid]] > 0
    if not inside[reach]:
        return 0.0
    outside = np.flatnonzero(~inside)
    left = outside[outside < reach].max(initial=-1)
    right = outside[outside > reach].min(initial=len(steps))
    return float(right - left - 1)


def largest_blob(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return None
    best = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
    return (labels == best).astype(np.uint8)


def draw(image_bgr, geometry):
    out = image_bgr.copy()
    thickness = max(2, round(max(out.shape[:2]) / 400))
    cv2.drawContours(out, [geometry.contour[:, None]], -1, (78, 167, 201), thickness)
    points = geometry.landmarks.astype(int)
    for a, b in CONNECTIONS:
        cv2.line(out, tuple(points[a]), tuple(points[b]), (255, 255, 255), thickness)
    for point in points:
        cv2.circle(out, tuple(point), thickness * 2, (237, 58, 124), -1)
    cv2.circle(out, geometry.palm_center, round(geometry.palm_radius), (230, 200, 60), thickness)
    cv2.circle(out, geometry.palm_center, thickness * 2, (230, 200, 60), -1)
    return out
