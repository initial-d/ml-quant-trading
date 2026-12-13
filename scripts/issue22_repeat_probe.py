"""Temporary evidence runner for issue 22."""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import public_data_validation as validation

original = validation.load_validation_panel

def capture(config):
    snapshot = Path(os.environ["RUNNER_TEMP"]) / "issue22-panel.pkl"
    mode = os.environ["ISSUE22_MODE"]
    if mode == "replay":
        with snapshot.open("rb") as f:
            panel = pickle.load(f)
    else:
        panel = original(config)
        if mode == "capture":
            with snapshot.open("wb") as f:
                pickle.dump(panel, f)
    hashes = {
        field: hashlib.sha256(getattr(panel, field).detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for field in ("open", "high", "low", "close", "volume", "vwap", "mask")
    }
    hashes["dates"] = hashlib.sha256(panel.dates.tobytes()).hexdigest()
    hashes["stocks"] = hashlib.sha256("\n".join(panel.stocks).encode()).hexdigest()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "panel-hashes.json").write_text(json.dumps(hashes, sort_keys=True))
    return panel

validation.load_validation_panel = capture
validation.main()
