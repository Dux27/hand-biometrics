import json
import sqlite3
from pathlib import Path

import numpy as np

DATABASE = Path(__file__).resolve().parents[2] / "hands.db"


def connect():
    db = sqlite3.connect(DATABASE)
    db.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, mean TEXT NOT NULL, std TEXT NOT NULL)")
    return db


def add_user(name, samples):
    """Store the mean and spread of the measurements; photos are never saved."""
    mean, std = samples.mean(axis=0), samples.std(axis=0)
    with connect() as db:
        db.execute("INSERT INTO users VALUES (?, ?, ?)", (name, json.dumps(mean.tolist()), json.dumps(std.tolist())))


def list_users():
    with connect() as db:
        rows = db.execute("SELECT name, mean FROM users ORDER BY name").fetchall()
    return [(name, np.array(json.loads(mean))) for name, mean in rows]


def find_user(name):
    return next((user for user in list_users() if user[0] == name), None)


def delete_user(name):
    with connect() as db:
        return db.execute("DELETE FROM users WHERE name = ?", (name,)).rowcount > 0
