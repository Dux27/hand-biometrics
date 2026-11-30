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
    mask: np.ndarray       # 1 = hand (fingertips to wrist)
    contour: np.ndarray    # N x 2, pixels
    palm_center: tuple
    palm_radius: float


class GeometryAnalyzer:
    def __init__(self):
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
        """HandGeometry, or None when no hand is found."""
        h, w = image_bgr.shape[:2]
        points = self.landmarks(image_bgr)
        if points is None:
            return None

        hand = largest_blob(self.segment(image_bgr, points) & finger_side(points, (h, w)))
        if hand is None:
            return None
        contours, _ = cv2.findContours(hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)[:, 0]

        palm = np.zeros_like(hand)
        cv2.fillPoly(palm, [cv2.convexHull(points[PALM].astype(np.int32))], 1)
        distance = cv2.distanceTransform(hand, cv2.DIST_L2, 5) * palm
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        return HandGeometry(points, hand, contour, (int(x), int(y)), float(distance[y, x]))

    def landmarks(self, image_bgr):
        """21 x 2 pixel points. Rotated copies are tried too: the landmarker
        often misses hands that point down."""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        for rotation in ROTATIONS:
            turned = rgb if rotation is None else cv2.rotate(rgb, rotation)
            result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=turned))
            if result.hand_landmarks:
                u, v = np.array([(p.x, p.y) for p in result.hand_landmarks[0]]).T
                return np.column_stack(unrotate(u, v, rotation)) * (w, h)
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
