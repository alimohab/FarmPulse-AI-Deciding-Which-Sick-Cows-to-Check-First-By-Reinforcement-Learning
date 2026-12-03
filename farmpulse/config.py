"""MDP parameters, taken unchanged from the FarmPulse RL notebook (version 2)."""
import os
from pathlib import Path

import numpy as np

SEED = 7

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FARMPULSE_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.environ.get("FARMPULSE_MODEL_DIR", ROOT / "models"))

HEALTH_COLS = ["lameness", "mastitis", "LPS", "acidosis", "other_disease"]
BEHAVIOURS = {"walking": "IN_ALLEYS", "eating": "EAT", "lying": "REST"}  # INRAE column names
TRAIN_FARMS = [1, 2, 3, 5]
TEST_FARMS = [4]

STEP_HOURS = 6
TAU = 2.0
BETA = 0.5
# Five behaviours, measured on every cow, plus two physiological signals.
BEHAVIOUR_MEASURES = ["walking", "eating", "lying", "drinking", "standing"]
MEASURES = BEHAVIOUR_MEASURES + ["temperature", "milk"]
# Measures a farm may not have (no drinking/standing classifier, no bolus, no milk meter):
# the observation tells the agent whether each was measured.
EXTRA_MEASURES = ["drinking", "standing", "temperature", "milk"]
# Score weights, summing to 1. Eating and body temperature weigh most, as the earliest signs.
LAMBDA = {"walking": 0.12, "eating": 0.22, "lying": 0.12, "drinking": 0.14, "standing": 0.08,
          "temperature": 0.20, "milk": 0.12}
# Sick cows eat, walk, drink, stand and milk less, and lie down more with a higher temperature.
FLAG_RULES = {"walking": "low", "eating": "low", "lying": "high", "drinking": "low", "standing": "low",
              "temperature": "high", "milk": "low"}
Z_FLOOR = {"walking": 0.25, "eating": 0.25, "lying": 0.5, "drinking": 0.05, "standing": 0.25,
           "temperature": 0.15, "milk": 1.0}
LEVELS = ["Normal", "Low", "Medium", "High", "Urgent"]
NORMAL, LOW, MEDIUM, HIGH, URGENT = range(5)
GAMMA = 0.95

VET, MONITOR_6H, MONITOR_24H = 0, 1, 2
ACTION_NAMES = {VET: "call vet + save record", MONITOR_6H: "monitor 6 h", MONITOR_24H: "monitor 24 h"}
DURATION = {VET: 2, MONITOR_6H: 1, MONITOR_24H: 4}
ACTION_COST = {VET: 0.3, MONITOR_6H: 0.05, MONITOR_24H: 0.0}
VET_EFFECT = np.array([0.0, 0.05, 0.2, 0.6, 0.8])
WELFARE_COST = np.array([0.0, 0.0, -0.15, -0.5, -1.0])
HORIZON = 28

OBS_DIM = 4 + 2 + 2 * len(MEASURES) + len(EXTRA_MEASURES) + 2
N_ACTIONS = 3

DAILY_VET_LIMIT = 2
