"""Screen new images against all earlier splits and evaluation uploads."""
from pathlib import Path
from leafy.v2.field23 import screen

ROOT = Path("artifacts/v24")
OUT = Path("experiments/v24")
TARGETS = ("healthy","rust","scab")

if __name__ == "__main__":
    screen(ROOT, OUT, TARGETS, ("v23",))
