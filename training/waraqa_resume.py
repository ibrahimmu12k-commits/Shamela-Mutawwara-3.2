"""Save training at epoch boundaries independently of the best inference model."""
from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def save_progress(path: Path, *, run, model, optimizer, scaler, ema, best, history,
                  step, augmentation_rng, start_metrics):
    # Keep the previous completed epoch usable if interrupted mid-write.
    kind, keys, position, gaussian, cached = np.random.get_state()
    payload = {
        "run": run, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "ema": ema, "best": best, "history": history,
        "step": step, "start_metrics": start_metrics,
        "random": random.getstate(), "augmentation": augmentation_rng.getstate(),
        "numpy": (kind, keys.tolist(), position, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if run["device"] == "cuda" else None,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix="resume-", suffix=".tmp") as f:
        temp = Path(f.name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_progress(path: Path, run: dict):
    if not path.exists():
        return None
    # Avoid materializing optimizer buffers twice in GPU memory.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["run"] != run:
        raise ValueError("Saved run does not match the data, weights or training settings. "
                         "Preserve the previous run in a separate folder before starting a new one.")
    epochs = [row["epoch"] for row in state["history"]]
    if not epochs or epochs != list(range(3, epochs[-1] + 1)) or epochs[-1] > 10:
        raise ValueError("Invalid Waraqa checkpoint history")
    return state


def restore_progress(state, *, model, optimizer, scaler, augmentation_rng):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["random"])
    augmentation_rng.setstate(state["augmentation"])
    kind, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
