"""Section 2 of the notebook: every setting in one place.

The first block is the repo's settings (unchanged), the second block holds the new options.
Paths default to this folder: put the dataset in ``data/`` and the outputs go to ``outputs/episodes/``.
Both can be overridden with the FARMPULSE_INPUT and FARMPULSE_OUT environment variables, as in the notebook.
"""
import os
from pathlib import Path

FOLDER = Path(__file__).resolve().parent

SEED = 7

INPUT_ROOT = Path(os.environ.get("FARMPULSE_INPUT", FOLDER / "data"))
OUT_DIR = Path(os.environ.get("FARMPULSE_OUT", FOLDER / "outputs" / "episodes"))

# ---- repo settings (unchanged) ----
HEALTH_COLS = ["lameness", "mastitis", "LPS", "acidosis", "other_disease"]
BEHAVIOURS = {"walking": "IN_ALLEYS", "eating": "EAT", "lying": "REST"}
DECISION_FARMS = [4, 5]

STEP_HOURS = 1            # one snapshot / tuple per hour (the repo used 6)
TAU = 2.0
MEASURES = ["walking", "eating", "lying", "drinking"]
LAMBDA = {"walking": 0.15, "eating": 0.25, "lying": 0.15, "drinking": 0.15}
FLAG_RULES = {"walking": "low", "eating": "low", "lying": "high", "drinking": "low"}
Z_FLOOR = {"walking": 0.25, "eating": 0.25, "lying": 0.5, "drinking": 0.05}
LEVELS = ["Normal", "Low", "Medium", "High", "Urgent"]
NORMAL, LOW, MEDIUM, HIGH, URGENT = range(5)
AGE_EDGES = [24, 72]
AGE_NAMES = ["<24h", "24-72h", ">72h"]
MAX_AGE = 168

# ---- the 4 states and 4 actions of every episode ----
STATE_OF_LEVEL = {URGENT: "S1", HIGH: "S2", MEDIUM: "S3", LOW: "S4", NORMAL: "Normal"}  # Normal = terminal, no action
STATE_NAMES = {"S1": "Urgent", "S2": "High", "S3": "Medium", "S4": "Low"}
A1, A2, A3, A4 = range(4)
ACTION_LABELS = {A1: "A1", A2: "A2", A3: "A3", A4: "A4"}
ACTION_NAMES = {"A1": "call vet now", "A2": "check again in 6 h", "A3": "check again in 12 h", "A4": "check again in 24 h"}
CHECK_OF_LEVEL = {URGENT: A2, HIGH: A2, MEDIUM: A3, LOW: A4}  # logged check interval when the farm did not treat
TREAT_WINDOW_HOURS = 24
HORIZON = 14 * 24 // STEP_HOURS   # 14 days = 336 hourly steps
IMPUTE_DRINKING = False

# ---- new options (defaults keep the repo's behaviour) ----
NORMAL_STREAK = 1          # Normal snapshots in a row that end a case (hours, at 1 snapshot per hour)
HYSTERESIS_REPORT = [1, 6, 12]  # streaks compared in section 6: 1 h (repo rule), 6 h, 12 h of Normal
Z_MAX = 4.0                # graded flag reaches 1 at |z| = Z_MAX
USE_MM_EXTRAS = False      # also load MmCows CBT, milk and THI (extra columns only, not in S)
SPLIT_SEED = 42

# ---- MmCows (section 3) ----
MM_URL = "https://huggingface.co/datasets/neis-lab/mmcows/resolve/main/sensor_data.zip"
MM_ROOT = OUT_DIR.parent / "data/mmcows"
MM_PARTS = ("main_data/uwb/", "main_data/ankle/", "sub_data/health_records/", "behavior_labels/individual/")
if USE_MM_EXTRAS:
    MM_PARTS += ("main_data/cbt/", "main_data/milk/", "main_data/thi/")
