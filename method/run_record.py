"""Save effective trainer arguments alongside each run's outputs."""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch


def record(args, path, method, seed, selection):
    config = dict(vars(args), method=method, seed=seed)
    record = dict(config=config, command=sys.argv, selection=selection,
                  python=platform.python_version(), numpy=np.__version__,
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    Path(path).with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
