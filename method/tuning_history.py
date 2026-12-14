"""Collect the recorded configurations and full validation traces for a sweep."""
import argparse
import json
import re
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
for log in sorted(args.directory.rglob("*.log")):
    config = log.with_suffix(".json")
    if not config.exists():
        continue
    run = json.loads(config.read_text())
    if "selection" not in run:
        continue
    run["log"] = str(log)
    run["validation"] = [
        [int(epoch), float(score)] for epoch, score in
        re.findall(r"epoch (\d+).*?\bval_acc ([0-9.]+)", log.read_text())
    ]
    print(json.dumps(run))
