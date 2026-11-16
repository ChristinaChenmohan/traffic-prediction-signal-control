"""Verify published experimental evidence without downloading raw trajectories."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    checked = 0
    for group in ("v1", "v2"):
        directory = (ROOT / "experiment/reports" / group).resolve()
        manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest.items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Published artifact mismatch: " + str(path))
            checked += 1
        config_name = "online_counting_pilot.json" if group == "v1" else "online_counting_v2.json"
        config = json.loads((ROOT / "experiment/configs" / config_name).read_text(encoding="utf-8"))
        frozen = json.loads((directory / "frozen_protocol.json").read_text(encoding="utf-8"))
        if config != frozen:
            raise ValueError("Published protocol differs from runnable configuration")
    pilot = json.loads((ROOT / "experiment/reports/v1/pilot_summary.json").read_text(encoding="utf-8"))
    second = json.loads((ROOT / "experiment/reports/v2/v2_summary.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "experiment/reports/v2/selection_lock.json").read_text(encoding="utf-8"))
    if pilot["asof_windows_using_future_available_events"] != 0 or second["asof_future_uses"] != 0:
        raise ValueError("Timing audit did not pass")
    if second["selected_rule"] != lock["selected_rule"] or not second["new_date_acceptance"]:
        raise ValueError("Frozen selection/new-date evidence is inconsistent")
    print(f"Verified {checked} published artifact hashes and both frozen protocols; raw files not required.")


if __name__ == "__main__":
    main()
