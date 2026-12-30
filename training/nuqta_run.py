"""Local-only resumable phase summaries for the 4B run."""
import hashlib
import json
import re


def checked_vulkan(log):
    device = re.search(r"Vulkan0[^\n]*NVIDIA[^\n]*", log, re.I)
    offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if not (device and offload and int(offload[1]) > 0 and offload[1] == offload[2]):
        raise RuntimeError("No evidence of full NVIDIA Vulkan offload. Check llama-server log.")
    return {"device": device[0], "layers": int(offload[1])}


def suspected_loop(text):
    return bool(re.search(r"(.{6,80}?)\1{3,}", text, re.S))


def run_id(inputs):
    data = json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def load_phase(path, key):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    if data["key"] != key:
        raise ValueError(f"Previous run has different inputs. Preserve {path} separately.")
    return data["state"]


def save_phase(path, key, state):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"key": key, "state": state}, allow_nan=False), encoding="utf8")
    tmp.replace(path)
