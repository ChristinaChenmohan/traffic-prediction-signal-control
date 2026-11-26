"""Run the May 1 demonstration in a fresh output directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sumo_core as sim

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    origins = [f"2025-05-01 {hm}:00+00:00" for hm in ("07:45","08:00","08:15","08:30")]
    windows = sim.load_windows()
    net = sim.SCENE/"junction.net.xml"
    rows, queues, plans, digest = sim.replay_hour(origins,[windows[t] for t in origins],42,net,out)
    for name,table in [("comparison",rows),("queues",queues),("plans",plans)]:
        sim.table(out/(name+".csv"),table)
    manifest = dict(seed=42,origin_utc=origins[0],duration_s=3600,route_sha256=digest,
                    link_index_to_approach=sim.link_map(net),
                    sumo_version=subprocess.check_output([sim.binary("sumo"),"--version"]).decode().splitlines()[0])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    for log in out.glob("*/sumo.log"):
        if not log.stat().st_size:
            log.unlink()
