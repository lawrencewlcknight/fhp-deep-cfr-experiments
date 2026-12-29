"""Pinned evaluation inputs and selective, read-only staging from GCS."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN_FILE = HERE / "proposal.json"
CONTINUATION = HERE.parent / "exp15_sd_cfr_rich_ae_72h" / "source_contract.json"
PLAN_SHA256 = "383e784c35fa05b292165911ee00d516ef084be2a983f35953ba73a044a43847"


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if checksum(PLAN_FILE) != PLAN_SHA256:
    raise ValueError("Experiment 16 checkpoint index or comparison plan changed")
PLAN = json.loads(PLAN_FILE.read_bytes())
BUCKET = PLAN["source_bucket"]
CHECKPOINTS = PLAN["checkpoints"]
SEEDS = {c["experiment"]: c["seeds"] for c in PLAN["cohorts"]}


def validate_manifest(record, path):
    if checksum(path) != record["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    data = json.loads(path.read_bytes())
    if record["experiment"] == 15:
        valid = (
            data["format"] == "sd_cfr_chunked_uniform_v1"
            and data["weighting"] == "uniform"
            and data["embedding_size"] == 231
            and data["metadata"]["feature_encoder"]["id"] == "fhp_hand_board_strategic_ae_v1"
            and data["network_layers"] == [32] * 8
            and data["network_type"] == "residual_layer_norm_centered_advantage_mlp"
        )
    else:
        valid = (
            data["format"] == "steinberger_fhp_linear_archive_v1"
            and data["weighting"] == "linear_one_based"
            and data["seed"] == record["seed"]
            and data["encoder"]["id"] == "steinberger_fhp_three_card_v1"
            and data["encoder"]["feature_size"] == 151
            and data["archive_root"] == "../archive"
        )
    if not valid or data["completed_iterations"] != record["iterations"]:
        raise ValueError(f"Wrong implementation or iteration: {path}")
    expected = 1
    for chunk in data["chunks"]:
        name = chunk["path"]
        if (Path(name).name != name or not name.endswith(".npy")
                or chunk["first_iteration"] != expected or chunk["last_iteration"] < expected):
            raise ValueError(f"Invalid archive path or iteration gap: {path}")
        expected = chunk["last_iteration"] + 1
    if expected != record["iterations"] + 1:
        raise ValueError(f"Wrong archive boundary: {path}")
    return data["chunks"]


def inventory(root):
    """Check all four nested prefixes and bind the 48 h rich policy to Experiment 8."""
    original = json.loads(CONTINUATION.read_bytes())["workers"]
    prefixes, files = {}, {}
    for r in sorted(CHECKPOINTS, key=lambda x: x["nominal_hours"]):
        relative = Path(r["manifest"])
        chunks = validate_manifest(r, root / relative)
        key = r["experiment"], r["seed"]
        if key[0] == 15 and r["nominal_hours"] == 48:
            if original[str(key[1])]["files"]["archive/time_48h.json"] != r["sha256"]:
                raise ValueError("Rich 48 h checkpoint differs from the Experiment 8 continuation")
        previous = prefixes.get(key, [])
        if chunks[:len(previous)] != previous or len(chunks) <= len(previous):
            raise ValueError(f"Archive history changed for {key}")
        prefixes[key] = chunks
        for chunk in chunks[len(previous):]:
            path = relative.parent.parent / "archive" / chunk["path"]
            if path in files:
                raise ValueError(f"Repeated archive file: {path}")
            files[path] = chunk
    return files


def verify_local(root):
    files = inventory(root)
    for name, chunk in files.items():
        path = root / name
        if path.stat().st_size != chunk["size_bytes"] or checksum(path) != chunk["sha256"]:
            raise ValueError(f"Archive integrity mismatch: {path}")
    return describe(files)


def describe(files):
    return dict(manifests=len(CHECKPOINTS), chunks=len(files),
                archive_bytes=sum(c["size_bytes"] for c in files.values()))


def storage(*args):
    return subprocess.check_output(["gcloud", "storage", *args], text=True)


def check_bucket():
    info = json.loads(storage("buckets", "describe", BUCKET, "--format=json"))
    if (info["location"].lower(), info["location_type"].lower()) != ("europe-west1", "region"):
        raise ValueError("Experiment 16 requires a regional europe-west1 bucket")


def fetch(root, paths):
    by_parent = defaultdict(list)
    for name in paths:
        by_parent[name.parent].append(f"{BUCKET}/{name}")
    for parent, uris in by_parent.items():
        dest = root / parent
        dest.mkdir(parents=True, exist_ok=True)
        storage("cp", "--quiet", *uris, str(dest) + "/")


def stage(root, *, download):
    start = time.perf_counter()
    check_bucket()
    fetch(root, [Path(r["manifest"]) for r in CHECKPOINTS])
    files = inventory(root)
    if download:
        # Never copy replay buffers, solver state or unrelated policy checkpoints.
        fetch(root, files)
    else:
        patterns = sorted({f"{BUCKET}/{p.parent}/chunk_*.npy" for p in files})
        sizes = {}
        for line in storage("ls", "--long", *patterns).splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0].isdigit():
                sizes[fields[-1]] = int(fields[0])
        for path, chunk in files.items():
            if sizes.get(f"{BUCKET}/{path}") != chunk["size_bytes"]:
                raise ValueError(f"Missing object or unexpected length: {path}")
    return dict(**describe(files), bucket=BUCKET, location="europe-west1",
                transfer_seconds=time.perf_counter() - start,
                status="staged_for_verification" if download else "inventory_checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Download all policy files into this directory")
    args = parser.parse_args()
    if args.stage:
        result = stage(args.stage, download=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = stage(Path(tmp), download=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
