"""Frozen historical source identity; deliberately uses only the standard library."""
import hashlib
import json
from pathlib import Path

CONTRACT = json.loads(Path(__file__).with_name("source_contract.json").read_text())
SOURCE_COMMIT = CONTRACT["source_commit"]
SOURCE_URI = CONTRACT["source_bucket"] + "/" + CONTRACT["source_run_id"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_metadata(files, seed):
    """Verify exact historical metadata before trusting any referenced state."""
    expected = CONTRACT["workers"].get(str(seed))
    if expected is None:
        raise ValueError("Expected one of the original seeds: 0, 1, 2")
    for name, sha in expected["files"].items():
        if digest(files[name]) != sha:
            raise ValueError(f"Experiment 8 source identity mismatch: seed {seed}, {name}")
    return json.loads(files["training_state/manifest.json"])


def validate_local(worker, seed):
    worker = Path(worker)
    if (worker / "FAILURE.json").exists():
        raise ValueError("Source worker has a failure marker")
    return validate_metadata({n: (worker / n).read_bytes()
                              for n in CONTRACT["workers"][str(seed)]["files"]}, seed)
