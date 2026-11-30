import sqlite3
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request

from hand_identification import cli

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

cli.DATABASE = str(PROJECT_ROOT / "hands.db")

REGISTRATION_SAMPLES = 30
SCAN_SAMPLES = 3
AMBIGUOUS_GAP = 0.15
FEATURE_COUNT = 19

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")

# MediaPipe is not thread-safe.
detector = mp.solutions.hands.Hands(
    static_image_mode=False, max_num_hands=1, model_complexity=0
)
detector_lock = threading.Lock()


def error(message, status=400):
    return jsonify(error=message), status


def find_user(name):
    return next((user for user in cli.list_users() if user[0] == name), None)


def read_samples(expected):
    try:
        samples = np.array(request.json["samples"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if samples.shape != (expected, FEATURE_COUNT) or not np.isfinite(samples).all():
        return None
    return samples


@app.get("/")
def index():
    if not (FRONTEND_DIST / "index.html").is_file():
        return "Frontend not built: run `npm run build` in frontend/.", 503
    return app.send_static_file("index.html")


@app.post("/api/analyze")
def analyze():
    file = request.files.get("frame")
    if file is None:
        return error("Brak klatki obrazu.")
    frame = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return error("Nieprawidłowy obraz.")

    with detector_lock:
        result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if not result.multi_hand_landmarks:
        return jsonify(landmarks=None, features=None)

    hand = result.multi_hand_landmarks[0]
    features = cli.landmarks_features(hand, frame.shape)
    return jsonify(
        landmarks=[[point.x, point.y] for point in hand.landmark],
        features=None if features is None else features.tolist(),
    )


@app.get("/api/users")
def users():
    return jsonify([name for name, _, _ in cli.list_users()])


@app.delete("/api/users/<path:name>")
def delete(name):
    if not cli.delete_user(name):
        return error("Nie ma takiego użytkownika.", 404)
    return jsonify(message=f"Usunięto użytkownika: {name}")


@app.post("/api/register")
def register():
    name = str(request.json.get("name", "")).strip()
    samples = read_samples(REGISTRATION_SAMPLES)
    if not name:
        return error("Login nie może być pusty.")
    if find_user(name):
        return error("Taki login już istnieje w bazie.", 409)
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    mean = samples.mean(axis=0)
    std = np.maximum(samples.std(axis=0), 0.05)
    try:
        cli.save_template(name, mean, std)
    except sqlite3.IntegrityError:
        return error("Taki login już istnieje w bazie.", 409)
    return jsonify(message=f"Zarejestrowano użytkownika: {name}")


@app.post("/api/verify")
def verify():
    user = find_user(request.json.get("name"))
    samples = read_samples(SCAN_SAMPLES)
    if user is None:
        return error("Nie ma takiego użytkownika.", 404)
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    name, mean, std = user
    score = cli.match_score(samples, mean, std)
    return jsonify(name=name, score=score, matched=score < cli.THRESHOLD)


@app.post("/api/identify")
def identify():
    users = cli.list_users()
    samples = read_samples(SCAN_SAMPLES)
    if not users:
        return error("Brak użytkowników. Najpierw wykonaj rejestrację.")
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    scores = sorted(
        (cli.match_score(samples, mean, std), name) for name, mean, std in users
    )
    best_score, best_name = scores[0]
    if best_score >= cli.THRESHOLD:
        status = "no_match"
    elif len(scores) > 1 and scores[1][0] - best_score < AMBIGUOUS_GAP:
        status = "ambiguous"
    else:
        status = "match"
    return jsonify(
        status=status,
        name=best_name,
        ranking=[{"name": name, "score": score} for score, name in scores],
    )


def main():
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
