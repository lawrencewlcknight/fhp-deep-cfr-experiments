"""Train and resume author-reference SD-CFR on the thesis FHP game.

Active time covers both players' traversals, regret fitting and archive capture.
Policy manifests, duplicate-deal evaluation, full-state persistence and upload
have separate clocks. All recording occurs at complete outer iterations.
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
import resource
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from deep_cfr_poker.game import serialisable_game_definition
from deep_cfr_poker.experiment_utils import configure_run_logging
from deep_cfr_poker.steinberger_fhp import SteinbergerFHPSolver
from deep_cfr_poker.steinberger_fhp_evaluation import evaluate_checkpoint_policy
from .config import (
    AUTHOR_DEEP_CFR_COMMIT, AUTHOR_DEEP_CFR_URL, AUTHOR_POKERRL_COMMIT,
    AUTHOR_POKERRL_URL, DEFAULT_SEED, DEFAULT_TRAINING_HOURS, EXPERIMENT_ID,
    EXPERIMENT_NAME, RECORDING_CONFIG, build_config,
)

LOGGER = logging.getLogger(__name__)
REPOSITORY = Path(__file__).resolve().parents[3]
CHECKPOINT_TYPE = "steinberger_fhp_training_checkpoint"
SCHEMA_VERSION = 1


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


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
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
               REPOSITORY / "deep_cfr_poker/game.py",
               REPOSITORY / "deep_cfr_poker/paper_fhp_evaluation.py"]
    sources.extend(sorted((REPOSITORY / "deep_cfr_poker").glob("steinberger*.py")))
    sources.extend(sorted((REPOSITORY / "fhp_evaluation").rglob("*.py")))
    return {"python": sys.version, "platform": platform.platform(), "versions": versions,
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "source_sha256": {str(p.relative_to(REPOSITORY)): sha256(p) for p in sources},
            "cpu_count": os.cpu_count()}


def validate_resume_environment(saved, current):
    if saved["versions"] != current["versions"]:
        raise ValueError("Resume requires the recorded Torch, NumPy, OpenSpiel and SciPy versions")
    if saved["source_sha256"] != current["source_sha256"]:
        raise ValueError("Resume source files have changed; use the recorded source revision")
    if saved["python"].split()[0] != current["python"].split()[0]:
        raise ValueError("Resume requires the recorded Python version")


def peak_rss_bytes():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw if sys.platform == "darwin" else raw * 1024)


def unique_file_bytes(directory):
    """Logical file bytes with hard-linked endpoint aliases counted once."""
    seen = set()
    total = 0
    for path in Path(directory).rglob("*"):
        if path.is_file():
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            if identity not in seen:
                seen.add(identity)
                total += info.st_size
    return total


def _sync(output_dir, uri):
    if uri is None:
        return
    if not uri.startswith("gs://") or len(uri.removeprefix("gs://").split("/")) < 2:
        raise ValueError("--sync-uri must be a gs://bucket/run-prefix URI")
    exclude = r"(^|/).*\.(tmp|partial)(\.[^/]*)?$"
    archive = Path(output_dir) / "archive"
    if archive.is_dir():
        # Publish every dependency before replacing remote latest.pt/manifests.
        # A failed archive upload must leave the previous recovery pointer intact.
        subprocess.run(["gcloud", "storage", "rsync", "--recursive", "--exclude",
                        exclude, str(archive), uri.rstrip("/") + "/archive"], check=True)
    subprocess.run(["gcloud", "storage", "rsync", "--recursive", "--exclude",
                    exclude, str(output_dir), uri], check=True)


def _write_analysis(output_dir, state):
    rows = state["metrics"]
    write_json(output_dir / "analysis/checkpoint_metrics.json", rows)
    write_csv(output_dir / "analysis/checkpoint_metrics.csv", rows)
    write_csv(output_dir / "checkpoint_curves.csv", rows)
    write_csv(output_dir / "analysis/iteration_metrics.csv", state["iterations"])
    fields = ("iteration", "nodes_touched", "active_training_seconds", "training_hours",
              "vs_uniform_legal_mbb_per_hand", "vs_always_call_mbb_per_hand",
              "total_training_seconds")
    temporary = output_dir / "multiseed_curves.npz.tmp"
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, seed=np.asarray([state["seed"]], dtype=np.int64),
                            **{key: np.asarray([row[key] for row in rows]) for key in fields})
    temporary.replace(output_dir / "multiseed_curves.npz")


def _flatten_evaluation(evaluation, prefix="vs_"):
    metrics = {}
    for result in evaluation["results"]:
        name = result["policy_b"]
        for source, suffix in (("mean_mbb_per_hand", "mbb_per_hand"),
                               ("ci95_low_mbb_per_hand", "ci95_low"),
                               ("ci95_high_mbb_per_hand", "ci95_high")):
            metrics[f"{prefix}{name}_{suffix}"] = result[source]
    return metrics


def _record_policy(solver, state, output_dir, *, reasons, times, nodes):
    iteration = solver.completed_iterations
    manifest_relative = f"policies/seed_{state['seed']}_iter_{iteration}.json"
    evaluation_relative = f"analysis/evaluations/seed_{state['seed']}_iter_{iteration}.json"
    coordinates = {"seed": state["seed"], "iteration": iteration,
                   "nodes_touched": solver.nodes_touched,
                   "active_training_seconds": state["active_training_seconds"]}
    persistence_started = time.perf_counter()
    # This prefix references immutable shared chunks; never duplicate all history.
    solver.archive.checkpoint(path=output_dir / manifest_relative)
    write_json(output_dir / "policies" / f"seed_{state['seed']}_iter_{iteration}_metadata.json", {
        "experiment_id": EXPERIMENT_ID, "experiment_name": EXPERIMENT_NAME,
        "coordinates": coordinates, "game": serialisable_game_definition(),
        "config": state["training_config"], "historical_weighting": "linear",
        "policy_manifest_path": manifest_relative,
        "policy_manifest_sha256": sha256(output_dir / manifest_relative),
    })
    policy_manifest_seconds = time.perf_counter() - persistence_started
    state["persistence_seconds"] += policy_manifest_seconds
    evaluation_started = time.perf_counter()
    recording = state["recording_config"]
    policy = solver.policy(checkpoint=output_dir / manifest_relative)
    evaluation = evaluate_checkpoint_policy(
        solver.game, policy, num_deals=recording["evaluation_pairs_per_opponent"],
        seed=recording["evaluation_seed"],
        include_published_agents=recording["include_published_agents"],
        include_diagnostic_agents=True,
    )
    evaluation["coordinates"] = coordinates
    evaluation["policy_manifest_sha256"] = sha256(output_dir / manifest_relative)
    write_json(output_dir / evaluation_relative, evaluation)
    metrics = _flatten_evaluation(evaluation)
    monitor_evaluation_seconds = time.perf_counter() - evaluation_started
    endpoint_started = time.perf_counter()
    endpoint_hours = [hours for hours in recording["endpoint_hours"] if hours * 3600 in times]
    endpoint_relative = None
    endpoint_metrics = {}
    if endpoint_hours and recording["include_published_agents"]:
        endpoint_relative = f"analysis/evaluations/seed_{state['seed']}_iter_{iteration}_endpoint_rules.json"
        endpoint = evaluate_checkpoint_policy(
            solver.game, policy, num_deals=recording["endpoint_rule_pairs"],
            seed=recording["evaluation_seed"], include_published_agents=True,
            include_diagnostic_agents=False,
        )
        endpoint.update(coordinates=coordinates, crossed_endpoint_hours=endpoint_hours,
                        policy_manifest_sha256=sha256(output_dir / manifest_relative))
        write_json(output_dir / endpoint_relative, endpoint)
        endpoint_metrics = _flatten_evaluation(endpoint, prefix="endpoint_vs_")
    endpoint_evaluation_seconds = time.perf_counter() - endpoint_started if endpoint_relative else 0.0
    evaluation_seconds = time.perf_counter() - evaluation_started
    state["evaluation_seconds"] += evaluation_seconds
    row = {
        **coordinates, "training_hours": state["active_training_seconds"] / 3600,
        "checkpoint_id": f"iteration_{iteration}", "reasons": reasons,
        "crossed_time_boundaries_seconds": times, "crossed_node_boundaries": nodes,
        **{f"is_{hours}h_endpoint": hours * 3600 in times for hours in (12, 24, 36, 48, 72)},
        "is_node_15m_endpoint": 15_000_000 in nodes,
        "is_training_budget_endpoint": "training_budget" in reasons,
        "requested_training_hours": state["requested_training_hours"],
        "historical_weighting": "linear", **metrics, **endpoint_metrics,
        "total_training_seconds": state["active_training_seconds"],
        "evaluation_seconds": evaluation_seconds,
        "monitor_evaluation_seconds": monitor_evaluation_seconds,
        "endpoint_evaluation_seconds": endpoint_evaluation_seconds,
        "policy_manifest_persistence_seconds": policy_manifest_seconds,
        "peak_rss_bytes": peak_rss_bytes(),
        "policy_manifest_path": manifest_relative,
        "policy_manifest_sha256": sha256(output_dir / manifest_relative),
        "evaluation_path": evaluation_relative,
        "evaluation_sha256": sha256(output_dir / evaluation_relative),
        "endpoint_evaluation_path": endpoint_relative,
        "endpoint_evaluation_sha256": sha256(output_dir / endpoint_relative) if endpoint_relative else None,
        "monitor_pairs_per_opponent": recording["evaluation_pairs_per_opponent"],
        "endpoint_rule_pairs": recording["endpoint_rule_pairs"] if endpoint_relative else 0,
    }
    state["metrics"].append(row)
    _write_analysis(output_dir, state)
    LOGGER.info("Checkpoint seed=%s iteration=%s active_hours=%.4f nodes=%s vs_uniform_mbb=%.3f",
                state["seed"], iteration, row["training_hours"], solver.nodes_touched,
                row["vs_uniform_legal_mbb_per_hand"])
    return row


def _save_training_state(solver, state, output_dir, *, endpoint=False,
                         session_started=None, prior_wall_seconds=0.0):
    path = output_dir / "checkpoints/latest.pt"
    started = time.perf_counter()
    state["last_full_checkpoint_seconds"] = state["active_training_seconds"]
    canonical = path.parent / f"seed_{state['seed']}_iter_{solver.completed_iterations}_full.pt"
    if endpoint:
        state["end_checkpoint"] = str(canonical.relative_to(output_dir))
    if session_started is not None:
        # Durable cumulative wall ledger stops before this write. After a restart
        # it excludes this last save and any work after this recovery boundary.
        state["completed_session_wall_seconds"] = (
            prior_wall_seconds + time.perf_counter() - session_started)
    # Solver state borrows compact arrays; training is paused until this save ends.
    atomic_torch_save(path, {"type": CHECKPOINT_TYPE, "version": SCHEMA_VERSION,
                            "solver": solver.state_dict(), "run": state})
    if endpoint:
        if not canonical.exists():
            os.link(path, canonical)
        if state["active_training_seconds"] >= state["requested_training_hours"] * 3600:
            alias = path.parent / f"end_{state['requested_training_hours']:g}h.pt"
            if not alias.exists():
                os.link(path, alias)
    state["last_full_checkpoint_save_seconds"] = time.perf_counter() - started
    state["persistence_seconds"] += state["last_full_checkpoint_save_seconds"]
    state["full_checkpoint_save_seconds"] = state.get("full_checkpoint_save_seconds", 0.0) + state["last_full_checkpoint_save_seconds"]
    write_json(path.parent / "latest.json", {
        "path": "latest.pt", "seed": state["seed"], "iteration": solver.completed_iterations,
        "nodes_touched": solver.nodes_touched,
        "active_training_seconds": state["active_training_seconds"],
        "resumable": True, "format_version": SCHEMA_VERSION,
        "requires_shared_archive_directory": True,
    })


def _recording_config(smoke=False, checkpoint_interval_seconds=None):
    recording = deepcopy(RECORDING_CONFIG)
    if smoke:
        recording.update(checkpoint_interval_seconds=0.01, node_checkpoints=[1, 50, 100],
                         full_checkpoint_interval_seconds=0.02, evaluation_pairs_per_opponent=2,
                         endpoint_rule_pairs=2, include_published_agents=False)
    if checkpoint_interval_seconds is not None:
        if not math.isfinite(checkpoint_interval_seconds) or checkpoint_interval_seconds <= 0:
            raise ValueError("checkpoint interval must be positive and finite")
        recording["checkpoint_interval_seconds"] = float(checkpoint_interval_seconds)
    return recording


def run_training(*, output_dir, seed=DEFAULT_SEED, training_hours=DEFAULT_TRAINING_HOURS,
                 resume=False, smoke=False, device="cpu", torch_num_threads=None,
                 sync_uri=None, max_iterations=None, checkpoint_interval_seconds=None,
                 full_recipe_pilot=False):
    """Run one seed; time and optional pilot iteration limits are cumulative."""
    output_dir = Path(output_dir).resolve()
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    seed = int(seed)
    if not math.isfinite(training_hours) or training_hours <= 0:
        raise ValueError("training_hours must be positive and finite")
    if max_iterations is not None and (isinstance(max_iterations, bool) or
                                      int(max_iterations) != max_iterations or max_iterations < 1):
        raise ValueError("max_iterations must be a positive integer")
    if full_recipe_pilot:
        if smoke or resume or max_iterations not in (None, 1):
            raise ValueError("full-recipe pilot is one fresh production iteration, without smoke/resume")
        max_iterations = 1
    if sync_uri is not None and not sync_uri.startswith("gs://"):
        raise ValueError("sync_uri must be a gs:// URI")
    config = build_config(smoke=smoke, torch_num_threads=torch_num_threads)
    recording = _recording_config(smoke, checkpoint_interval_seconds)
    checkpoint = output_dir / "checkpoints/latest.pt"
    started = time.perf_counter()
    current_software = software_metadata()
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No resumable learner state: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("type") != CHECKPOINT_TYPE or payload.get("version") != SCHEMA_VERSION:
            raise ValueError("Unsupported full training checkpoint")
        state = payload["run"]
        if state["seed"] != seed or state["training_config"] != config:
            raise ValueError("Resume seed and learning configuration must match the saved run")
        if state["recording_config"] != recording or bool(state["smoke"]) != bool(smoke):
            raise ValueError("Resume must retain the original recording and smoke configuration")
        if training_hours < state["requested_training_hours"]:
            raise ValueError("The cumulative training target cannot decrease on resume")
        validate_resume_environment(state["provenance"], current_software)
        if state["sessions"][-1]["device"] != device:
            raise ValueError("Resume must use the original device type")
        solver = SteinbergerFHPSolver(config, seed, device=device, archive_dir=output_dir / "archive")
        solver.load_state_dict(payload["solver"])
        del payload
        state["resume_count"] += 1
        _write_analysis(output_dir, state)
    else:
        if checkpoint.exists() or (output_dir / "experiment_metadata.json").exists():
            raise FileExistsError("Run already exists; use --resume or a new output directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        solver = SteinbergerFHPSolver(config, seed, device=device, archive_dir=output_dir / "archive")
        state = {"seed": seed, "smoke": bool(smoke), "training_config": config,
                 "recording_config": recording, "active_training_seconds": 0.0,
                 "evaluation_seconds": 0.0, "persistence_seconds": 0.0, "sync_seconds": 0.0,
                 "completed_session_wall_seconds": 0.0, "last_full_checkpoint_seconds": 0.0,
                 "next_time_boundary": recording["checkpoint_interval_seconds"],
                 "remaining_node_boundaries": list(recording["node_checkpoints"]),
                 "metrics": [], "iterations": [], "resume_count": 0,
                 "provenance": current_software, "sessions": []}
    prior_wall_seconds = state["completed_session_wall_seconds"]
    state["requested_training_hours"] = float(training_hours)
    state["sessions"].append({"started_utc": datetime.now(timezone.utc).isoformat(),
                             "resume": bool(resume), "device": device,
                             "target_training_hours": training_hours,
                             "max_iterations": max_iterations, "full_recipe_pilot": full_recipe_pilot,
                             "software": current_software})
    metadata = {"experiment_id": EXPERIMENT_ID, "experiment_name": EXPERIMENT_NAME,
                "status": "running", "seeds": [seed], "completed_seeds": [], "smoke": smoke,
                "training_config": config, "recording_config": recording,
                "requested_training_hours": training_hours,
                "stopping_rule": "First complete outer iteration reaching cumulative active training target",
                "max_iterations": max_iterations, "full_recipe_pilot": full_recipe_pilot,
                "sources": {"deep_cfr": {"url": AUTHOR_DEEP_CFR_URL, "commit": AUTHOR_DEEP_CFR_COMMIT},
                            "pokerrl": {"url": AUTHOR_POKERRL_URL, "commit": AUTHOR_POKERRL_COMMIT}},
                "fidelity": solver.fidelity_metadata(), "provenance": state["provenance"],
                "sessions": state["sessions"], "game": serialisable_game_definition(),
                "clock_definition": "active=traversal+advantage fitting+archive capture; policy manifests, "
                    "evaluation, persistence and upload are separate",
                "metric_definition": "Duplicate-deal winnings in milli-big-blinds per hand; "
                    "pair-based Student-t 95% CIs are match uncertainty, not global exploitability",
                "node_definition": "Training recursion visits including chance and terminal states; evaluation excluded"}
    write_json(output_dir / "experiment_metadata.json", metadata)
    if not resume:
        _save_training_state(solver, state, output_dir, session_started=started,
                             prior_wall_seconds=prior_wall_seconds)
    sync_started = time.perf_counter()
    _sync(output_dir, sync_uri)
    state["sync_seconds"] += time.perf_counter() - sync_started
    LOGGER.info("Starting Experiment 11 seed=%s target_active_hours=%g smoke=%s config=%s",
                seed, training_hours, smoke, config)
    target_seconds = training_hours * 3600
    while state["active_training_seconds"] < target_seconds:
        if max_iterations is not None and solver.completed_iterations >= max_iterations:
            break
        iteration_started = time.perf_counter()
        diagnostics = solver.train_iteration()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(solver.device)
        duration = time.perf_counter() - iteration_started
        state["active_training_seconds"] += duration
        state["iterations"].append({**diagnostics, "seed": seed,
                                    "active_training_seconds": state["active_training_seconds"],
                                    "iteration_seconds": duration, "peak_rss_bytes": peak_rss_bytes()})
        times = []
        # Retain every crossed threshold, including overshoot beyond a target.
        while state["active_training_seconds"] >= state["next_time_boundary"]:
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
            _save_training_state(solver, state, output_dir, session_started=started,
                             prior_wall_seconds=prior_wall_seconds)
        if (reasons or full_due) and not (final or limit):
            sync_started = time.perf_counter()
            _sync(output_dir, sync_uri)
            state["sync_seconds"] += time.perf_counter() - sync_started
    complete = state["active_training_seconds"] >= target_seconds
    _write_analysis(output_dir, state)
    _save_training_state(solver, state, output_dir, endpoint=True,
                         session_started=started, prior_wall_seconds=prior_wall_seconds)
    persisted_wall_seconds = state["completed_session_wall_seconds"]
    session_wall_seconds = time.perf_counter() - started
    state["completed_session_wall_seconds"] = prior_wall_seconds + session_wall_seconds
    status = "complete" if complete else "iteration_limit_reached"
    final_row = state["metrics"][-1] if state["metrics"] else {}
    summary = {"status": status, "experiment_id": EXPERIMENT_ID, "seed": seed,
               "smoke": smoke, "requested_training_hours": training_hours,
               "iteration": solver.completed_iterations, "nodes_touched": solver.nodes_touched,
               "active_training_seconds": state["active_training_seconds"],
               "training_hours": state["active_training_seconds"] / 3600,
               "total_training_seconds": state["active_training_seconds"],
               "evaluation_seconds": state["evaluation_seconds"],
               "persistence_seconds": state["persistence_seconds"], "sync_seconds": state["sync_seconds"],
               "completed_session_wall_seconds": state["completed_session_wall_seconds"],
               "persisted_cumulative_wall_seconds_through_checkpoint_start": persisted_wall_seconds,
               "cumulative_wall_clock_scope": "Prior sessions end at their last persisted checkpoint start; "
                   "their final checkpoint write and later work are excluded",
               "resume_count": state["resume_count"], "num_checkpoints": len(state["metrics"]),
               "latest_checkpoint_path": "checkpoints/latest.pt",
               "end_checkpoint_path": state["end_checkpoint"], "archive_directory": "archive",
               "peak_rss_bytes": peak_rss_bytes(),
               "archive_bytes": unique_file_bytes(output_dir / "archive"),
               "checkpoint_bytes": unique_file_bytes(output_dir / "checkpoints"),
               "last_full_checkpoint_save_seconds": state["last_full_checkpoint_save_seconds"],
               "full_checkpoint_save_seconds": state["full_checkpoint_save_seconds"],
               "session_wall_seconds_through_final_checkpoint": session_wall_seconds,
               "wall_clock_scope": "Completed session through final full checkpoint; final report upload excluded",
               **{key: final_row.get(key) for key in ("vs_uniform_legal_mbb_per_hand",
                    "vs_always_call_mbb_per_hand", "policy_manifest_path", "evaluation_path")}}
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
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--training-hours", type=float,
                       help="Cumulative active training target; production default72h")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--full-recipe-pilot", action="store_true")
    train.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    train.add_argument("--torch-num-threads", type=int)
    train.add_argument("--max-iterations", type=int, help="Optional cumulative pilot iteration limit")
    train.add_argument("--sync-uri", help="Upload complete checkpoint generations to GCS")
    train.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir pointing to the existing run")
    run_dir = args.output_dir or args.output_root / (
        f"{EXPERIMENT_NAME}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_seed_{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_run_logging(run_dir, verbose=args.verbose)
    hours = args.training_hours if args.training_hours is not None else (0.00001 if args.smoke else 72.0)
    try:
        result = run_training(output_dir=run_dir, seed=args.seed, training_hours=hours,
                              resume=args.resume, smoke=args.smoke, device=args.device,
                              torch_num_threads=args.torch_num_threads, sync_uri=args.sync_uri,
                              max_iterations=args.max_iterations, full_recipe_pilot=args.full_recipe_pilot)
    except Exception as error:
        LOGGER.exception("Experiment 11 failed; completed checkpoints remain available")
        write_json(run_dir / "failed_seeds.json", [{"seed": args.seed, "error": str(error)}])
        raise
    (run_dir / "failed_seeds.json").unlink(missing_ok=True)
    LOGGER.info("Finished: %s", result)


if __name__ == "__main__":
    main()
