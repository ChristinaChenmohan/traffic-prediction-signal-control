"""Small shared contract for availability checks and upstream handoff."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("east", "west", "south", "north")
LAGS = (60, 45, 30, 15)
BIN_MS = 900000
COUNTS = [f"past_{lag}m_{arm}_confirmed" for lag in LAGS for arm in ARMS]
TARGETS = [f"{arm}_target_first_touch" for arm in ARMS]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, frame):
    path = Path(path)
    temp = path.with_name(path.name + ".writing")
    frame.to_csv(temp, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    temp.replace(path)


def implementation_digest():
    paths = sorted(Path(__file__).parent.glob("*.py")) + [ROOT / "traffic_preprocessing/asof_pipeline.py", ROOT / "experiment/online_counting.py"]
    return hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in paths)).hexdigest()
