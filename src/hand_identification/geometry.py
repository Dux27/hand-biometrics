"""Hand geometry from two MediaPipe models: the hand landmarker finds the
skeleton, the interactive segmenter cuts out the hand around the palm centre."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from hand_identification import config

MODELS = Path(__file__).resolve().parents[2] / "models"
PALM = [0, 1, 5, 9, 13, 17]
FINGERS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
# Bones whose middle is used to measure finger width, and the finger each belongs to.
WIDTH_BONES = [(2, 3), (5, 6), (6, 7), (9, 10), (10, 11), (13, 14), (14, 15), (17, 18), (18, 19)]
BONE_FINGER = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4])
SKELETON_FEATURES = 19

POSE_MIN = {
    "straight": config.MIN_STRAIGHTNESS,
    "spread": config.MIN_SPREAD,
    "size": config.MIN_HAND_SIZE,
    "margin": config.MIN_BORDER_MARGIN,
}
POSE_MAX = {"tilt": config.MAX_TILT}

vision = mp.tasks.vision
RegionOfInterest = vision.InteractiveSegmenterRegionOfInterest


@dataclass
class HandGeometry:
    landmarks: np.ndarray
    contour: np.ndarray
    palm_center: tuple
    palm_radius: float
    features: np.ndarray
    pose: dict

    def pose_problems(self):
        return ([name for name, limit in POSE_MIN.items() if self.pose[name] < limit]
                + [name for name, limit in POSE_MAX.items() if self.pose[name] > limit])


class GeometryAnalyzer:
    def __init__(self):
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
            num_hands=1,
        ))
        self.segmenter = vision.InteractiveSegmenter.create_from_options(vision.InteractiveSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELS / "magic_touch.tflite")),
            output_category_mask=True,
        ))

    def __call__(self, image):
        scale = min(1.0, config.MAX_IMAGE_SIDE / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            return None
        h, w = image.shape[:2]
        x, y, z = np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]]).T
        points = np.column_stack([x * w, y * h])
        depth = z * w

        hand = largest_blob(self.segment(rgb, points) & finger_side(points, (h, w)))
        if hand is None:
            return None
        contours, _ = cv2.findContours(hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)[:, 0]
        center, radius = palm_circle(hand, points)

        features = np.concatenate([skeleton_features(points), contour_features(hand, points, radius)])
        return HandGeometry(
            landmarks=points / scale,
            contour=np.round(contour / scale).astype(np.int32),
            palm_center=(round(center[0] / scale), round(center[1] / scale)),
            palm_radius=radius / scale,
            features=features,
            pose=measure_pose(points, depth, (h, w)),
        )

    def segment(self, rgb, points):
        h, w = rgb.shape[:2]
        size = palm_length(points)
        x0, y0 = np.maximum(points.min(axis=0) - config.CROP_MARGIN * size, 0).astype(int)
        x1, y1 = np.minimum(points.max(axis=0) + config.CROP_MARGIN * size, (w, h)).astype(int)
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])

        cx, cy = points[PALM].mean(axis=0) - (x0, y0)
        keypoint = mp.tasks.components.containers.keypoint.NormalizedKeypoint(cx / (x1 - x0), cy / (y1 - y0))
        roi = RegionOfInterest(format=RegionOfInterest.Format.KEYPOINT, keypoint=keypoint)
        result = self.segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), roi)

        selected = np.zeros((h, w), bool)
        selected[y0:y1, x0:x1] = result.category_mask.numpy_view() == 0
        # The segmenter can spill into the background, mostly between the fingers.
        return selected & near_skeleton(points, (h, w))


def palm_length(points):
    return np.linalg.norm(points[9] - points[0])


def skeleton_features(points):
    distances = np.linalg.norm(points[1:] - points[0], axis=1) / palm_length(points)
    return np.delete(distances, 8)  # landmark 9 is always at distance 1


def contour_features(mask, points, palm_radius):
    size = palm_length(points)
    middles = np.array([(points[a] + points[b]) / 2 for a, b in WIDTH_BONES])
    widths = []
    for (a, b), middle, finger in zip(WIDTH_BONES, middles, BONE_FINGER):
        # Touching fingers leave no gap in the mask, so stop halfway to the next finger.
        nearest = np.linalg.norm(middles[BONE_FINGER != finger] - middle, axis=1).min()
        widths.append(width_across(mask, middle, points[b] - points[a], min(config.FINGER_REACH * size, nearest / 2)))
    palm = width_across(mask, (points[5] + points[17]) / 2, points[9] - points[0], config.PALM_REACH * size)
    return np.array([*widths, palm, palm_radius]) / size


def palm_circle(hand, points):
    palm = np.zeros_like(hand)
    cv2.fillPoly(palm, [cv2.convexHull(points[PALM].astype(np.int32))], 1)
    distance = cv2.distanceTransform(hand, cv2.DIST_L2, 5) * palm
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    return (x, y), float(distance[y, x])


def measure_pose(points, depth, shape):
    h, w = shape
    size = palm_length(points)
    index, pinky = points[8] - points[5], points[20] - points[17]
    cosine = index @ pinky / (np.linalg.norm(index) * np.linalg.norm(pinky))
    margin = min(points[:, 0].min(), points[:, 1].min(), w - points[:, 0].max(), h - points[:, 1].max())
    return {
        "straight": min(straightness(points, finger) for finger in FINGERS),
        "spread": float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        "tilt": float(abs(depth[5] - depth[17]) / size),
        "size": float(size / min(h, w)),
        "margin": float(margin / min(h, w)),
    }


def straightness(points, finger):
    along_bones = sum(np.linalg.norm(points[b] - points[a]) for a, b in zip(finger, finger[1:]))
    return float(np.linalg.norm(points[finger[-1]] - points[finger[0]]) / along_bones)


def near_skeleton(points, shape):
    region = np.zeros(shape, np.uint8)
    wrist = points[0] - config.WRIST_CUT * (points[9] - points[0])
    cv2.fillPoly(region, [cv2.convexHull(np.vstack([points[PALM], wrist]).astype(np.int32))], 1)
    for a, b in CONNECTIONS:
        cv2.line(region, tuple(points[a].astype(int)), tuple(points[b].astype(int)), 1)
    radius = max(1, round(config.SKELETON_REACH * palm_length(points)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(region, kernel).astype(bool)


def finger_side(points, shape):
    axis = points[9] - points[0]
    cut = points[0] - config.WRIST_CUT * axis
    ys, xs = np.mgrid[:shape[0], :shape[1]]
    return (xs - cut[0]) * axis[0] + (ys - cut[1]) * axis[1] > 0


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
    return (labels == stats[1:, cv2.CC_STAT_AREA].argmax() + 1).astype(np.uint8)


def draw(image, geometry):
    out = image.copy()
    thickness = max(2, round(max(out.shape[:2]) / 400))
    cv2.drawContours(out, [geometry.contour[:, None]], -1, (78, 167, 201), thickness)
    points = geometry.landmarks.astype(int)
    for a, b in CONNECTIONS:
        cv2.line(out, tuple(points[a]), tuple(points[b]), (255, 255, 255), thickness)
    for point in points:
        cv2.circle(out, tuple(point), thickness * 2, (237, 58, 124), -1)
    cv2.circle(out, geometry.palm_center, round(geometry.palm_radius), (230, 200, 60), thickness)
    return out
