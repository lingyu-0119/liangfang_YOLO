from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
SAMPLES_FILE = BASE_DIR / "data" / "samples.json"

A4_SHORT_MM = 210.0
A4_LONG_MM = 297.0
A4_ASPECT_RATIO = A4_LONG_MM / A4_SHORT_MM

YOLO_CONF = 0.20
YOLO_IOU = 0.55
MIN_AREA = 800

CLASS_A4 = "A4_paper"
CLASS_BOX = "box"

SMALL_SLOT = (350.0, 250.0, 350.0)
MEDIUM_SLOT = (450.0, 350.0, 450.0)
LARGE_SLOT = (600.0, 450.0, 600.0)