import sqlite3
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request

from hand_identification import biometrics, config, database
from hand_identification.geometry import GeometryAnalyzer

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"

app = Flask(__name__, static_folder=FRONTEND, static_url_path="")
analyzer = GeometryAnalyzer()
analyzer_lock = threading.Lock()  # MediaPipe models are not thread-safe


def error(message, status=400):
    return jsonify(error=message), status


def read_samples(count):
    try:
        samples = np.array(request.json["samples"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if samples.shape != (count, biometrics.FEATURE_COUNT) or not np.isfinite(samples).all():
        return None
    return samples


@app.get("/")
def index():
    if not (FRONTEND / "index.html").is_file():
        return "Frontend not built: run `npm run build` in frontend/.", 503
    return app.send_static_file("index.html")


@app.get("/api/config")
def settings():
    return jsonify(
        registrationSamples=config.REGISTRATION_SAMPLES,
        scanSamples=config.SCAN_SAMPLES,
        pauseMs=round(config.CAPTURE_PAUSE * 1000),
        jpegQuality=config.JPEG_QUALITY,
    )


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
    features, hints = biometrics.check_frame(geometry)
    if geometry is None:
        return jsonify(landmarks=None, contour=None, palm=None, features=None, hints=hints)

    h, w = frame.shape[:2]
    step = max(1, len(geometry.contour) // config.CONTOUR_POINTS)
    x, y = geometry.palm_center
    return jsonify(
        landmarks=(geometry.landmarks / (w, h)).tolist(),
        contour=(geometry.contour[::step] / (w, h)).tolist(),
        palm={"x": x / w, "y": y / h, "r": geometry.palm_radius / w},
        features=None if features is None else features.tolist(),
        hints=hints,
    )


@app.get("/api/users")
def users():
    return jsonify([{"name": name, "current": biometrics.is_current(template)}
                    for name, template in database.list_users()])


@app.delete("/api/users/<path:name>")
def delete(name):
    if not database.delete_user(name):
        return error("Nie ma takiego użytkownika.", 404)
    return jsonify(message=f"Usunięto użytkownika: {name}")


@app.post("/api/register")
def register():
    name = str(request.json.get("name", "")).strip()
    samples = read_samples(config.REGISTRATION_SAMPLES)
    if not name:
        return error("Login nie może być pusty.")
    if samples is None:
        return error("Nieprawidłowe pomiary.")
    try:
        database.add_user(name, samples)
    except sqlite3.IntegrityError:
        return error("Taki login już istnieje w bazie.", 409)
    return jsonify(message=f"Zarejestrowano użytkownika: {name}")


@app.post("/api/verify")
def verify():
    user = database.find_user(request.json.get("name"))
    samples = read_samples(config.SCAN_SAMPLES)
    if user is None:
        return error("Nie ma takiego użytkownika.", 404)
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    name, template = user
    if not biometrics.is_current(template):
        return error(f"Wzorzec {name} jest ze starszej wersji programu. Zarejestruj tę osobę ponownie.", 409)
    score = biometrics.match_score(samples, template)
    return jsonify(name=name, score=score, threshold=config.THRESHOLD, matched=score < config.THRESHOLD)


@app.post("/api/identify")
def identify():
    users = database.list_users()
    samples = read_samples(config.SCAN_SAMPLES)
    if not users:
        return error("Brak użytkowników. Najpierw wykonaj rejestrację.")
    if samples is None:
        return error("Nieprawidłowe pomiary.")

    scores, status = biometrics.identify(samples, users)
    if not scores:
        return error("Wszystkie wzorce są ze starszej wersji programu. Zarejestruj osoby ponownie.", 409)
    return jsonify(
        status=status,
        name=scores[0][1],
        ranking=[{"name": name, "score": score} for score, name in scores],
    )


def main():
    app.run(host=config.HOST, port=config.PORT)


if __name__ == "__main__":
    main()
