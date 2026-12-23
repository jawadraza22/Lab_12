"""Shared feature definitions. Kept importable so joblib can reload the pipelines."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "model" / "models.joblib"
FEATURES = ["hour", "workday", "last_hour", "last_week"]
UNITS = {
    "hour": "local start hour (0-23)",
    "workday": "0 = weekend or holiday, 1 = workday",
    "last_hour": "rentals in the previous completed hour",
    "last_week": "rentals in this hour seven days earlier",
    "cnt": "rentals per hour",
}
LIMITS = {"hour": (0, 23), "workday": (0, 1),
          "last_hour": (0, 1000), "last_week": (0, 1000)}
CUTOFF = 100
LABELS = {0: "Below threshold", 1: "Check extra bikes"}


def time_slot(calendar):
    """Make 48 possible slots. For example, 08:00 is slot 8 or 32."""
    slot = calendar["hour"] + 24 * calendar["workday"]
    return slot.to_frame("slot")


def slot_interactions(matrix):
    """Allow the linear model's two slopes to change by time of day."""
    # The preprocessor puts the one-hot slot columns first, then the two counts.
    slots = matrix[:, :-2]
    last_hour = matrix[:, -2:-1]
    last_week = matrix[:, -1:]
    return np.hstack([slots, slots * last_hour, slots * last_week])
