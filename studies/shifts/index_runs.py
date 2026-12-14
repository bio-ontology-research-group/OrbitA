"""Index fresh graph_train runs for frozen-checkpoint evaluation."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
base = root / "checkpoints"
runs = []
seen = set()
for model in sorted(base.rglob("*_best.pt")):
    prefix = model.name.removesuffix("_best.pt")
    config = json.loads(model.with_name(prefix + ".json").read_text())["config"]
    if config["task"] != "conn" or config["V"] not in (6, 10):
        continue
    record = {k: config[k] for k in ("V", "method", "K", "M", "seed")}
    if record["method"] != "orbit":
        record["M"] = 0
    key = tuple(record.values())
    if key in seen:
        raise ValueError(f"Duplicate run {key}")
    seen.add(key)
    record["files"] = [
        {"path": str(p.relative_to(base)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in (model, model.with_name(prefix + "_preds.npz"))
    ]
    runs.append(record)
if not runs:
    raise SystemExit("No V=6 or V=10 connectivity runs under studies/shifts/checkpoints")
(root / "manifest.json").write_text(json.dumps({"runs": runs}, indent=2))
