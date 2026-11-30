import sqlite3
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request

from hand_identification import cli
from hand_identification.segmentation.geometry import GeometryAnalyzer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

cli.DATABASE = str(PROJECT_ROOT / "hands.db")

CONTOUR_POINTS = 200  # contour sent to the browser for drawing

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")

# MediaPipe is not thread-safe.
analyzer = GeometryAnalyzer(rotations=False)
analyzer_lock = threading.Lock()


def error(message, status=400):
    return jsonify(error=message), status


def find_user(name):
    return next((user for user in cli.list_users() if user[0] == name), None)


def read_samples(expected):
    try:
        samples = np.array(request.json["samples"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if samples.shape != (expected, cli.FEATURE_COUNT) or not np.isfinite(samples).all():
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

    with analyzer_lock:
        geometry = analyzer(frame)
    features, hints = cli.check_frame(geometry)
    if geometry is None:
        return jsonify(landmarks=None, contour=None, palm=None, features=None, hints=hints)

    h, w = frame.shape[:2]
    size = np.array([w, h])
    step = max(1, len(geometry.contour) // CONTOUR_POINTS)
    x, y = geometry.palm_center
    return jsonify(
        landmarks=(geometry.landmarks / size).tolist(),
        contour=(geometry.contour[::step] / size).tolist(),
        palm={"x": x / w, "y": y / h, "r": geometry.palm_radius / w},
        features=None if features is None else features.tolist(),
        hints=hints,
    )


@app.get("/api/users")
def users():
    return jsonify([{"name": name, "current": cli.is_current(mean)} for name, mean, _ in cli.list_users()])


@app.delete("/api/users/<path:name>")
def delete(name):
    if not cli.delete_user(name):
        return error("Nie ma takiego użytkownika.", 404)
    return jsonify(message=f"Usunięto użytkownika: {name}")


@app.post("/api/register")
def register():
    name = str(request.json.get("name", "")).strip()
    samples = read_samples(cli.REGISTRATION_SAMPLES)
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
    samples = read_samples(cli.SCAN_SAMPLES)
    if user is None:
        return error("Nie ma takiego użytkownika.", 404)
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    name, mean, _ = user
    if not cli.is_current(mean):
        return error(f"Wzorzec {name} jest ze starszej wersji programu. Zarejestruj tę osobę ponownie.", 409)
    score = cli.match_score(samples, mean)
    return jsonify(name=name, score=score, threshold=cli.THRESHOLD, matched=score < cli.THRESHOLD)


@app.post("/api/identify")
def identify():
    users = cli.list_users()
    samples = read_samples(cli.SCAN_SAMPLES)
    if not users:
        return error("Brak użytkowników. Najpierw wykonaj rejestrację.")
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    scores, status = cli.identify(samples, users)
    if not scores:
        return error("Wszystkie wzorce są ze starszej wersji programu. Zarejestruj osoby ponownie.", 409)
    return jsonify(
        status=status,
        name=scores[0][1],
        ranking=[{"name": name, "score": score} for score, name in scores],
    )


def main():
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
