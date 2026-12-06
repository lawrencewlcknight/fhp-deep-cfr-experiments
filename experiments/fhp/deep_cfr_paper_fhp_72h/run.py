"""Train and resume the paper-configured FHP Deep CFR reference experiment.

The active clock covers traversal and advantage fitting. Independent average
policy extraction, duplicate-deal evaluation, persistence, and upload have separate
clocks. Every plotted coordinate is the actual completed-iteration boundary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from deep_cfr_poker.game import serialisable_game_definition
from deep_cfr_poker.paper_fhp_evaluation import evaluate_checkpoint_policy
from deep_cfr_poker.experiment_utils import configure_run_logging
from deep_cfr_poker.paper_fhp import PaperFHPSolver

from .config import (
    DEFAULT_SEED, EXPERIMENT_ID, EXPERIMENT_NAME, PAPER_URL,
    RECORDING_CONFIG, SUPPLEMENT_URL, LEDUC_REFERENCE_COMMIT, build_config,
)

LOGGER = logging.getLogger(__name__)
REPOSITORY = Path(__file__).resolve().parents[3]
CHECKPOINT_TYPE = "deep_cfr_paper_fhp_training_state"
POLICY_TYPE = "deep_cfr_paper_fhp_policy_snapshot"
SCHEMA_VERSION = 1


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})
    temporary.replace(path)


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def software_metadata():
    versions = {}
    for package in ("torch", "numpy", "open_spiel", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    def git(*args):
        result = subprocess.run(["git", "-C", str(REPOSITORY), *args],
                                capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    sources = [Path(__file__), Path(__file__).with_name("config.py"),
               REPOSITORY / "deep_cfr_poker/paper_fhp.py",
               REPOSITORY / "deep_cfr_poker/game.py",
               REPOSITORY / "deep_cfr_poker/paper_fhp_evaluation.py"]
    sources.extend(sorted((REPOSITORY / "fhp_evaluation").rglob("*.py")))
    return {"python": sys.version, "platform": platform.platform(),
            "versions": versions, "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--porcelain"),
            "source_sha256": {str(p.relative_to(REPOSITORY)): sha256(p) for p in sources},
            "cpu_count": os.cpu_count()}


def validate_resume_environment(saved, current):
    for package in ("torch", "numpy", "open_spiel", "scipy"):
        if saved["versions"][package] != current["versions"][package]:
            raise ValueError(f"Resume requires the recorded {package} version "
                             f"{saved['versions'][package]}; restore the saved environment")
    if saved["source_sha256"].keys() != current["source_sha256"].keys():
        raise ValueError("Resume source file set has changed; use the recorded revision")
    for source in saved["source_sha256"]:
        if saved["source_sha256"][source] != current["source_sha256"][source]:
            raise ValueError(f"Resume learner source has changed: {source}; use the recorded revision")


def _sync(output_dir, uri):
    if uri is None:
        return
    if not uri.startswith("gs://") or len(uri.removeprefix("gs://").split("/")) < 2:
        raise ValueError("--sync-uri must be a gs://bucket/run-prefix URI")
    subprocess.run(["gcloud", "storage", "rsync", "--recursive",
                    "--exclude", r"(^|/).*\.tmp$", str(output_dir), uri], check=True)


def _write_analysis(output_dir, state):
    rows = state["metrics"]
    write_json(output_dir / "analysis/checkpoint_metrics.json", rows)
    write_csv(output_dir / "analysis/checkpoint_metrics.csv", rows)
    write_csv(output_dir / "checkpoint_curves.csv", rows)
    write_csv(output_dir / "analysis/iteration_metrics.csv", state["iterations"])
    # Numeric, pickle-free arrays for the repository's usual curve tooling.
    fields = ("iteration", "nodes_touched", "active_training_seconds", "training_hours",
              "vs_uniform_legal_mbb_per_hand", "vs_always_call_mbb_per_hand",
              "total_training_seconds")
    temporary = output_dir / "multiseed_curves.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, seed=np.asarray([state["seed"]], dtype=np.int64),
                            **{key: np.asarray([row[key] for row in rows]) for key in fields})
    temporary.replace(output_dir / "multiseed_curves.npz")


def _record_policy(solver, state, output_dir, *, reasons, times, nodes):
    iteration = solver.completed_iterations
    # Separate reproducible seed; fitting must not advance the learner RNGs.
    extraction_seed = (state["seed"] * 1_000_003 + iteration * 97 + 31) % (2**32)
    started = time.perf_counter()
    network, fit = solver.fit_average_policy(extraction_seed)
    if str(solver.device).startswith("cuda"):
        torch.cuda.synchronize(solver.device)
    fitting_seconds = time.perf_counter() - started
    state["policy_fitting_seconds"] += fitting_seconds
    filename = f"seed_{state['seed']}_iter_{iteration}_snapshot.pt"
    snapshot_relative = f"snapshots/{filename}"
    evaluation_relative = f"analysis/evaluations/seed_{state['seed']}_iter_{iteration}.json"
    coordinates = {"seed": state["seed"], "iteration": iteration,
                   "nodes_touched": solver.nodes_touched,
                   "active_training_seconds": state["active_training_seconds"]}
    persistence_started = time.perf_counter()
    atomic_torch_save(output_dir / snapshot_relative, {
        "type": POLICY_TYPE, "version": SCHEMA_VERSION,
        "experiment_name": EXPERIMENT_NAME, "seed": state["seed"],
        "checkpoint_iteration": iteration, "game": serialisable_game_definition(),
        "solver_config": solver.config,
        "policy_state_dict": {key: tensor.detach().cpu()
                              for key, tensor in network.state_dict().items()},
        "coordinates": coordinates, "extraction_seed": extraction_seed,
    })
    state["persistence_seconds"] += time.perf_counter() - persistence_started
    evaluation_started = time.perf_counter()
    recording = state["recording_config"]
    evaluation = evaluate_checkpoint_policy(
        solver.game, solver.policy_for_network(network),
        num_deals=recording["evaluation_pairs_per_opponent"],
        seed=recording["evaluation_seed"],
        include_published_agents=recording["include_published_agents"],
    )
    evaluation["coordinates"] = coordinates
    evaluation["policy_snapshot_sha256"] = sha256(output_dir / snapshot_relative)
    write_json(output_dir / evaluation_relative, evaluation)
    metrics = {}
    for result in evaluation["results"]:
        name = result["policy_b"]
        for source, suffix in (("mean_mbb_per_hand", "mbb_per_hand"),
                               ("ci95_low_mbb_per_hand", "ci95_low"),
                               ("ci95_high_mbb_per_hand", "ci95_high")):
            metrics[f"vs_{name}_{suffix}"] = result[source]
    evaluation_seconds = time.perf_counter() - evaluation_started
    state["evaluation_seconds"] += evaluation_seconds
    row = {
        **coordinates, "training_hours": state["active_training_seconds"] / 3600,
        "checkpoint_id": f"iteration_{iteration}", "reasons": reasons,
        "crossed_time_boundaries_seconds": times, "crossed_node_boundaries": nodes,
        "is_12h_endpoint": 12 * 3600 in times,
        "is_24h_endpoint": 24 * 3600 in times,
        "is_36h_endpoint": 36 * 3600 in times,
        "is_48h_endpoint": 48 * 3600 in times,
        "is_72h_endpoint": 72 * 3600 in times,
        "is_node_15m_endpoint": 15_000_000 in nodes,
        "is_training_budget_endpoint": "training_budget" in reasons,
        "requested_training_hours": state["requested_training_hours"],
        **metrics, "policy_extraction_seed": extraction_seed,
        "policy_fitting_seconds": fitting_seconds,
        "cumulative_policy_fitting_seconds": state["policy_fitting_seconds"],
        "total_training_seconds": state["active_training_seconds"] + state["policy_fitting_seconds"],
        "evaluation_seconds": evaluation_seconds,
        "policy_snapshot_path": snapshot_relative, "evaluation_path": evaluation_relative,
        "policy_snapshot_sha256": sha256(output_dir / snapshot_relative),
        "evaluation_sha256": sha256(output_dir / evaluation_relative),
        "policy_fit_diagnostics": fit,
    }
    state["metrics"].append(row)
    _write_analysis(output_dir, state)
    LOGGER.info("Checkpoint seed=%s iteration=%s active_hours=%.4f nodes=%s vs_uniform_mbb=%.3f",
                state["seed"], iteration, row["training_hours"], solver.nodes_touched,
                row["vs_uniform_legal_mbb_per_hand"])
    return row


def _save_training_state(solver, state, output_dir, *, endpoint=False):
    path = output_dir / "checkpoints/latest.pt"
    started = time.perf_counter()
    state["last_full_checkpoint_seconds"] = state["active_training_seconds"]
    if endpoint:
        canonical = path.parent / f"seed_{state['seed']}_iter_{solver.completed_iterations}_full.pt"
        state["end_checkpoint"] = str(canonical.relative_to(output_dir))
    payload = {"type": CHECKPOINT_TYPE, "version": SCHEMA_VERSION,
               "solver": solver.state_dict(), "run": state}
    atomic_torch_save(path, payload)
    # Hard links retain immutable endpoint generations without another huge copy.
    if endpoint:
        if not canonical.exists():
            os.link(path, canonical)
        if state["active_training_seconds"] >= state["requested_training_hours"] * 3600:
            alias = path.parent / f"end_{state['requested_training_hours']:g}h.pt"
            if not alias.exists():
                os.link(path, alias)
    state["persistence_seconds"] += time.perf_counter() - started
    write_json(path.parent / "latest.json", {
        "path": "latest.pt", "seed": state["seed"],
        "iteration": solver.completed_iterations, "nodes_touched": solver.nodes_touched,
        "active_training_seconds": state["active_training_seconds"],
        "resumable": True, "format_version": SCHEMA_VERSION,
    })


def run_training(*, output_dir, seed=DEFAULT_SEED, training_hours=72.0, resume=False,
                 smoke=False, device="cpu", torch_num_threads=None, sync_uri=None,
                 max_iterations=None, checkpoint_interval_seconds=None):
    """Run one seed. The duration and iteration limit are cumulative on resume."""
    output_dir = Path(output_dir).resolve()
    seed = int(seed)
    if not math.isfinite(training_hours) or training_hours <= 0:
        raise ValueError("training_hours must be positive and finite")
    if max_iterations is not None and max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if sync_uri is not None and not sync_uri.startswith("gs://"):
        raise ValueError("sync_uri must be a gs:// URI")
    config = build_config(smoke=smoke, torch_num_threads=torch_num_threads)
    recording = dict(RECORDING_CONFIG)
    if smoke:
        recording.update(checkpoint_interval_seconds=0.01, node_checkpoints=[1, 50, 100],
                         full_checkpoint_interval_seconds=0.02, evaluation_pairs_per_opponent=2,
                         include_published_agents=False)
    if checkpoint_interval_seconds is not None:
        if not math.isfinite(checkpoint_interval_seconds) or checkpoint_interval_seconds <= 0:
            raise ValueError("checkpoint interval must be positive and finite")
        recording["checkpoint_interval_seconds"] = float(checkpoint_interval_seconds)
    checkpoint = output_dir / "checkpoints/latest.pt"
    started = time.perf_counter()
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No resumable learner state: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("type") != CHECKPOINT_TYPE or payload.get("version") != SCHEMA_VERSION:
            raise ValueError("Unsupported full training checkpoint")
        state = payload["run"]
        if state["seed"] != seed or state["training_config"] != config:
            raise ValueError("Resume seed and learning configuration must match the saved run")
        if state["recording_config"] != recording:
            raise ValueError("Resume must retain the original recording configuration")
        if bool(state["smoke"]) != bool(smoke):
            raise ValueError("Cannot resume a smoke run as a production experiment")
        if training_hours < state["requested_training_hours"]:
            raise ValueError("The cumulative training target cannot decrease on resume")
        validate_resume_environment(state["provenance"], software_metadata())
        if state["sessions"][-1]["device"] != device:
            raise ValueError("Resume must use the original device type")
        solver = PaperFHPSolver(config, seed, device=device)
        solver.load_state_dict(payload["solver"])
        del payload
        state["resume_count"] += 1
        _write_analysis(output_dir, state)
    else:
        if checkpoint.exists() or (output_dir / "experiment_metadata.json").exists():
            raise FileExistsError("Run already exists; use --resume or a new output directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        solver = PaperFHPSolver(config, seed, device=device)
        state = {"seed": seed, "smoke": bool(smoke), "training_config": config,
                 "recording_config": recording, "active_training_seconds": 0.0,
                 "policy_fitting_seconds": 0.0, "evaluation_seconds": 0.0,
                 "persistence_seconds": 0.0, "sync_seconds": 0.0,
                 "completed_session_wall_seconds": 0.0,
                 "last_full_checkpoint_seconds": 0.0,
                 "next_time_boundary": recording["checkpoint_interval_seconds"],
                 "remaining_node_boundaries": list(recording["node_checkpoints"]),
                 "metrics": [], "iterations": [], "resume_count": 0,
                 "provenance": software_metadata(), "sessions": []}
    state["requested_training_hours"] = float(training_hours)
    # A long final iteration may have crossed boundaries beyond the old target.
    # Associate them with that saved policy instead of fabricating later crossings.
    if resume and state["metrics"]:
        prior_row = state["metrics"][-1]
        while (state["next_time_boundary"] <= state["active_training_seconds"]
               and state["next_time_boundary"] <= training_hours * 3600):
            prior_row["crossed_time_boundaries_seconds"].append(state["next_time_boundary"])
            state["next_time_boundary"] += recording["checkpoint_interval_seconds"]
        for hours in (12, 24, 36, 48, 72):
            prior_row[f"is_{hours}h_endpoint"] = hours * 3600 in prior_row["crossed_time_boundaries_seconds"]
    state["sessions"].append({"started_utc": datetime.now(timezone.utc).isoformat(),
                              "resume": bool(resume), "device": device,
                              "target_training_hours": training_hours,
                              "software": software_metadata()})
    metadata = {"experiment_id": EXPERIMENT_ID, "experiment_name": EXPERIMENT_NAME,
                "status": "running", "seeds": [seed], "completed_seeds": [],
                "smoke": smoke, "training_config": config, "recording_config": recording,
                "requested_training_hours": training_hours, "sources": [PAPER_URL, SUPPLEMENT_URL],
                "fidelity": solver.fidelity_metadata(),
                "leduc_reference_commit": LEDUC_REFERENCE_COMMIT,
                "provenance": state["provenance"], "sessions": state["sessions"],
                "clock_definition": "active=traversal+advantage fitting; all policy fitting, "
                    "evaluation, persistence and upload recorded separately",
                "metric_definition": "Fixed-seed duplicate-deal head-to-head winnings in "
                    "milli-big-blinds per hand; Student-t 95% CIs over deal pairs. "
                    "Opponent-specific performance, not global exploitability.",
                "node_definition": "every recursive traversal invocation, including chance "
                    "and terminal states; evaluation does not increment this counter"}
    write_json(output_dir / "experiment_metadata.json", metadata)
    if not resume:
        _save_training_state(solver, state, output_dir)
    sync_started = time.perf_counter()
    _sync(output_dir, sync_uri)
    state["sync_seconds"] += time.perf_counter() - sync_started
    LOGGER.info("Starting FHP training seed=%s target_active_hours=%g smoke=%s config=%s",
                seed, training_hours, smoke, config)
    target_seconds = training_hours * 3600
    while state["active_training_seconds"] < target_seconds:
        if max_iterations is not None and solver.completed_iterations >= max_iterations:
            break
        iteration_started = time.perf_counter()
        diagnostics = solver.train_iteration()
        if device.startswith("cuda"):
            torch.cuda.synchronize(solver.device)
        duration = time.perf_counter() - iteration_started
        state["active_training_seconds"] += duration
        state["iterations"].append({**diagnostics, "seed": seed,
                                    "active_training_seconds": state["active_training_seconds"],
                                    "iteration_seconds": duration})
        LOGGER.info("Iteration %s complete: %.3f active hours, %s nodes",
                    solver.completed_iterations, state["active_training_seconds"] / 3600,
                    solver.nodes_touched)
        times = []
        while (state["active_training_seconds"] >= state["next_time_boundary"]
               and state["next_time_boundary"] <= target_seconds):
            times.append(state["next_time_boundary"])
            state["next_time_boundary"] += recording["checkpoint_interval_seconds"]
        nodes = [n for n in state["remaining_node_boundaries"] if n <= solver.nodes_touched]
        state["remaining_node_boundaries"] = [n for n in state["remaining_node_boundaries"]
                                              if n > solver.nodes_touched]
        final = state["active_training_seconds"] >= target_seconds
        limit = max_iterations is not None and solver.completed_iterations >= max_iterations
        reasons = (["first_iteration"] if not state["metrics"] else [])
        reasons += (["time"] if times else []) + (["nodes"] if nodes else [])
        reasons += (["training_budget"] if final else []) + (["iteration_limit"] if limit else [])
        if reasons:
            _record_policy(solver, state, output_dir, reasons=reasons, times=times, nodes=nodes)
        full_due = (state["active_training_seconds"] - state["last_full_checkpoint_seconds"]
                    >= recording["full_checkpoint_interval_seconds"])
        if full_due and not (final or limit):
            _save_training_state(solver, state, output_dir)
            sync_started = time.perf_counter()
            _sync(output_dir, sync_uri)
            state["sync_seconds"] += time.perf_counter() - sync_started
    complete = state["active_training_seconds"] >= target_seconds
    state["completed_session_wall_seconds"] += time.perf_counter() - started
    # Final save is mandatory even for a controlled pilot/iteration stop.
    _write_analysis(output_dir, state)
    _save_training_state(solver, state, output_dir, endpoint=True)
    status = "complete" if complete else "iteration_limit_reached"
    final_row = state["metrics"][-1] if state["metrics"] else {}
    summary = {"status": status, "experiment_id": EXPERIMENT_ID, "seed": seed,
               "smoke": smoke, "requested_training_hours": training_hours,
               "iteration": solver.completed_iterations, "nodes_touched": solver.nodes_touched,
               "active_training_seconds": state["active_training_seconds"],
               "training_hours": state["active_training_seconds"] / 3600,
               "policy_fitting_seconds": state["policy_fitting_seconds"],
               "total_training_seconds": state["active_training_seconds"] + state["policy_fitting_seconds"],
               "evaluation_seconds": state["evaluation_seconds"],
               "persistence_seconds": state["persistence_seconds"],
               "sync_seconds": state["sync_seconds"],
               "completed_session_wall_seconds": state["completed_session_wall_seconds"],
               "resume_count": state["resume_count"], "num_checkpoints": len(state["metrics"]),
               "latest_checkpoint_path": "checkpoints/latest.pt",
               "end_checkpoint_path": state["end_checkpoint"],
               **{key: final_row.get(key) for key in ("vs_uniform_legal_mbb_per_hand",
                    "vs_always_call_mbb_per_hand", "policy_snapshot_path", "evaluation_path")}}
    write_json(output_dir / "analysis/training_summary.json", summary)
    write_csv(output_dir / "seed_summary.csv", [summary])
    metadata.update(status=status, completed_seeds=[seed] if complete else [])
    write_json(output_dir / "experiment_metadata.json", metadata)
    _sync(output_dir, sync_uri)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    destination = train.add_mutually_exclusive_group()
    destination.add_argument("--output-dir", "--run-dir", type=Path, dest="output_dir")
    destination.add_argument("--output-root", type=Path, default=Path("outputs"))
    seeds = train.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=DEFAULT_SEED)
    seeds.add_argument("--seeds", help="One seed per isolated process/VM")
    train.add_argument("--training-hours", type=float, default=None,
                       help="Cumulative active training target, including prior sessions; default 72")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    train.add_argument("--torch-num-threads", type=int)
    train.add_argument("--max-iterations", type=int, help="Cumulative limit for a timing pilot")
    train.add_argument("--sync-uri", help="Upload complete checkpoint generations to GCS")
    train.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.seeds:
        values = args.seeds.split(",")
        if len(values) != 1:
            parser.error("Run each seed in its own process/VM; --seeds accepts one value here")
        try:
            args.seed = int(values[0])
        except ValueError:
            parser.error("--seeds must be an integer")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir/--run-dir pointing to the existing run")
    run_dir = args.output_dir or args.output_root / (
        f"{EXPERIMENT_NAME}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_seed_{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_run_logging(run_dir, verbose=args.verbose)
    hours = args.training_hours if args.training_hours is not None else (0.00001 if args.smoke else 72.0)
    try:
        result = run_training(output_dir=run_dir, seed=args.seed, training_hours=hours,
                              resume=args.resume, smoke=args.smoke, device=args.device,
                              torch_num_threads=args.torch_num_threads, sync_uri=args.sync_uri,
                              max_iterations=args.max_iterations)
    except Exception as error:
        LOGGER.exception("Experiment 10 failed; completed checkpoints remain available")
        write_json(run_dir / "failed_seeds.json", [{"seed": args.seed, "error": str(error)}])
        raise
    (run_dir / "failed_seeds.json").unlink(missing_ok=True)
    LOGGER.info("Finished: %s", result)


if __name__ == "__main__":
    main()
