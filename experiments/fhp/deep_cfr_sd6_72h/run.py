"""Train/resume Experiment 14 for 72 solver hours, including policy fitting."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import importlib.util
import json
import logging
import math
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch

from deep_cfr_poker.game import load_fhp_game, serialisable_game_definition
from deep_cfr_poker.paper_fhp_evaluation import evaluate_checkpoint_policy, load_evaluation_policy
from deep_cfr_poker.seeding import set_seed
from experiments.fhp.deep_cfr_paper_fhp_72h.run import (
    sha256, write_csv, write_json,
)
from .config import make_solver, build_config, EXPERIMENT_ID, EXPERIMENT_NAME, RECORDING, REFERENCE, SEEDS, TRAINING_HOURS
from experiments.fhp.deep_cfr_selected_72h.memory import memory_monitor

LOGGER = logging.getLogger(__name__)
FORMAT = "deep_cfr_sd6_fhp_72h_v1"
ROOT = Path(__file__).resolve().parents[3]


def provenance():
    paths = [*sorted((ROOT / "deep_cfr_poker").rglob("*.py")),
             *sorted((ROOT / "fhp_evaluation").rglob("*.py")),
             *sorted(Path(__file__).parent.glob("*.py")),
             Path(__file__).with_name("sd6_reference.json"),
             Path(__file__).with_name("requirements-cloud.txt"),
             ROOT / "experiments/fhp/deep_cfr_paper_fhp_72h/run.py",
             ROOT / "experiments/fhp/deep_cfr_selected_72h/memory.py"]
    return dict(python=platform.python_version(),
                packages={name: importlib.metadata.version(name)
                          for name in ("torch", "numpy", "open_spiel", "scipy")},
                source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in paths},
                torch_threads=torch.get_num_threads(),
                ray_version=(importlib.metadata.version("ray")
                             if importlib.util.find_spec("ray") is not None else None))


def sync_outputs(output, uri, *, full=False):
    if uri:
        excluded = r"(^|/).*\.tmp$" if full else r"(^|/)(checkpoints/|.*\.tmp$)"
        subprocess.run(["gcloud", "storage", "rsync", "--recursive",
                        "--exclude=" + excluded, str(output), uri], check=True)


@contextmanager
def isolated_rng():
    """Snapshot loading and external evaluation must not affect future training."""
    py, np_state, pt = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(pt)


def save_checkpoint(path, solver, state, config, prov):
    LOGGER.info("Saving recovery checkpoint at iteration=%s", solver._iteration - 1)
    payload = dict(format=FORMAT, config=config, provenance=prov,
        game=serialisable_game_definition(), run_state=state,
        solver=solver.extract_full_model(include_buffers=True, include_rng_state=True))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    # Protocol 5 keeps losslessly packed replay compact during serialization.
    torch.save(payload, temporary, pickle_protocol=5)
    temporary.replace(path)


def restore_checkpoint(path, solver, *, seed, config, prov, recording):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    canonical = lambda value: json.dumps(value, sort_keys=True)
    if payload.get("format") != FORMAT:
        raise ValueError("Not an Experiment 14 recovery checkpoint")
    if canonical(payload["config"]) != canonical(config) or payload["provenance"] != prov:
        raise ValueError("Resume requires identical configuration, source and runtime")
    if payload["game"] != serialisable_game_definition():
        raise ValueError("Resume game mismatch")
    state, saved = payload["run_state"], payload["solver"]
    if state["seed"] != seed or state["recording"] != recording:
        raise ValueError("Resume seed or recording configuration mismatch")
    required = ("strategy_buffer", "advantage_buffers", "rng_state",
                "policy_opt_state_dict", "advantage_opt_state_dicts")
    if any(k not in saved for k in required):
        raise ValueError("Incomplete learner checkpoint")
    if (saved["iteration"] - 1) % config["num_iterations"]:
        raise ValueError("Checkpoint is not at a complete schedule boundary")
    solver.load_full_model(saved, map_location="cpu")
    return state


def record_policy(solver, state, out, config, reasons):
    iteration = int(solver._iteration - 1)
    relative = f"snapshots/seed_{state['seed']}_iter_{iteration}_snapshot.pt"
    evaluation_path = f"analysis/evaluations/seed_{state['seed']}_iter_{iteration}.json"
    solver.save_policy_snapshot(out / relative, seed=state["seed"],
        target_iteration=iteration, experiment_name=EXPERIMENT_NAME,
        game_name="FHP", solver_config=config)
    coordinates = dict(seed=state["seed"], iteration=iteration,
        nodes_touched=int(solver._nodes_touched),
        training_hours=state["training_seconds"] / 3600,
        total_training_seconds=state["training_seconds"])
    started = time.perf_counter()
    recording = state["recording"]
    with isolated_rng():
        policy = load_evaluation_policy(out / relative, solver._game)
        evaluation = evaluate_checkpoint_policy(solver._game, policy,
            num_deals=recording["evaluation_pairs"], seed=recording["evaluation_seed"],
            include_published_agents=recording["include_published_agents"])
    # The shared evaluator's default name refers to Exp. 10; identify this learner.
    for result in evaluation["results"]:
        result["policy_a"] = EXPERIMENT_NAME
    elapsed = time.perf_counter() - started
    state["evaluation_seconds"] += elapsed
    digest = sha256(out / relative)
    evaluation.update(coordinates=coordinates, policy_snapshot_sha256=digest)
    write_json(out / evaluation_path, evaluation)
    metrics = {}
    for result in evaluation["results"]:
        for source, suffix in (("mean_mbb_per_hand", "mbb_per_hand"),
                               ("ci95_low_mbb_per_hand", "ci95_low"),
                               ("ci95_high_mbb_per_hand", "ci95_high")):
            metrics[f"vs_{result['policy_b']}_{suffix}"] = result[source]
    row = dict(**coordinates, reasons=reasons, **metrics,
               policy_snapshot_path=relative, policy_snapshot_sha256=digest,
               evaluation_path=evaluation_path, evaluation_seconds=elapsed,
               cumulative_evaluation_seconds=state["evaluation_seconds"],
               policy_training_events=int(solver._policy_training_events),
               iterations_since_policy_train=int(solver._iterations_since_policy_train))
    state["policies"].append(row)
    write_json(out / "policy_inventory.json", state["policies"])
    write_json(out / "analysis/checkpoint_metrics.json", state["policies"])
    write_csv(out / "checkpoint_curves.csv", state["policies"])


def finite(value):
    """Unavailable solver diagnostics are JSON null, never invented metrics."""
    return float(value) if value is not None and math.isfinite(float(value)) else None


def train(*, output_dir, seed, training_hours=TRAINING_HOURS, smoke=False,
          resume=False, max_blocks=None, sync_uri=None, torch_threads=1, backend="ray"):
    if not math.isfinite(training_hours) or training_hours <= 0:
        raise ValueError("training_hours must be finite and positive")
    if not smoke and training_hours != TRAINING_HOURS:
        raise ValueError("Production Experiment 14 has a fixed 72-hour budget")
    if seed not in SEEDS or torch_threads != 1:
        raise ValueError("Invalid seed or thread count")
    if backend not in {"serial", "ray"} or (not smoke and backend != "ray"):
        raise ValueError("Production Experiment 14 requires the Ray backend")
    if max_blocks is not None and max_blocks < 1:
        raise ValueError("max_blocks must be positive")
    if sync_uri and (not sync_uri.startswith("gs://") or len(sync_uri[5:].split("/")) < 2):
        raise ValueError("sync_uri must identify a GCS run prefix")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoints/latest.pt"
    if not resume and ((out / "experiment_metadata.json").exists() or checkpoint.exists()):
        raise FileExistsError("Output already contains a run; use --resume explicitly")
    torch.set_num_threads(torch_threads)
    config = build_config(smoke)
    recording = dict(RECORDING)
    if smoke:
        recording.update(evaluation_pairs=2, include_published_agents=False)
    prov = provenance()
    set_seed(seed)
    solver = make_solver(load_fhp_game(), config, seed=seed, backend=backend)
    state = dict(seed=seed, recording=recording, training_seconds=0.0,
        evaluation_seconds=0.0, completed_blocks=0, diagnostics=[], policies=[],
        next_record_seconds=recording["snapshot_seconds"],
        next_full_seconds=recording["full_checkpoint_seconds"],
        iteration_1050_recorded=False, node_15m_recorded=False, resume_count=0)
    if resume:
        state = restore_checkpoint(checkpoint, solver, seed=seed, config=config,
                                   prov=prov, recording=recording)
        state["resume_count"] += 1
    target = training_hours * 3600
    if target <= state["training_seconds"]:
        raise ValueError("Requested cumulative budget has already been reached")
    metadata = dict(experiment_id=EXPERIMENT_ID, experiment_name=EXPERIMENT_NAME,
        seed=seed, smoke=smoke, config=config, provenance=prov,
        sd6_reference=REFERENCE, parallel_execution=solver.parallel_metadata, game=serialisable_game_definition(),
        input_representation=solver.feature_encoder.metadata(),
        input_size=solver._embedding_size,
        requested_training_hours=training_hours, recording=recording,
        clock_definition="elapsed solve blocks including traversal, advantage fitting, normal policy fitting and routine diagnostics; excludes sampled evaluation, checkpointing and uploads",
        stopping_rule=f"first complete {config['num_iterations']}-iteration block crossing budget",
        exact_exploitability=False, status="running")
    write_json(out / "experiment_metadata.json", metadata)
    # Rebuild indexes from the recovered state; later unreferenced files are not results.
    write_csv(out / "training_diagnostics.csv", state["diagnostics"])
    write_csv(out / "checkpoint_curves.csv", state["policies"])
    write_json(out / "policy_inventory.json", state["policies"])
    write_json(out / "analysis/checkpoint_metrics.json", state["policies"])
    if not resume:
        save_checkpoint(checkpoint, solver, state, config, prov)
        sync_outputs(out, sync_uri, full=True)
    session_start = time.perf_counter()
    session_blocks = 0
    try:
        # Actor startup is setup, outside the cumulative training clock.
        solver._start_workers()
        while state["training_seconds"] < target:
            offset = state["training_seconds"]
            started = time.perf_counter()
            result = solver.solve()
            state["training_seconds"] += time.perf_counter() - started
            if any(not bool(torch.isfinite(parameter).all())
                   for network in [solver._policy_network, *solver._advantage_networks]
                   for parameter in network.parameters()):
                raise RuntimeError("Nonfinite trained network parameters")
            state["completed_blocks"] += 1
            session_blocks += 1
            iteration = int(solver._iteration - 1)
            diag = result.diagnostics
            for j, global_iteration in enumerate(diag["iteration"]):
                state["diagnostics"].append(dict(
                    seed=seed, iteration=int(global_iteration),
                    nodes_touched=int(result.nodes_touched[j]),
                    training_hours=(offset + diag["wall_clock_seconds"][j]) / 3600,
                    policy_loss=finite(diag["policy_loss"][j]),
                    policy_training_events=int(diag["policy_training_events"][j]),
                    policy_gradient_steps=int(diag["policy_gradient_steps"][j]),
                    iterations_since_policy_train=int(diag["iterations_since_policy_train"][j]),
                    strategy_buffer_size=int(diag["strategy_buffer_size"][j]),
                    advantage_buffer_size_player_0=int(diag["advantage_buffer_size_player_0"][j]),
                    advantage_buffer_size_player_1=int(diag["advantage_buffer_size_player_1"][j])))
            final = state["training_seconds"] >= target
            pilot_stop = max_blocks is not None and session_blocks >= max_blocks
            reasons = ["first_block"] if not state["policies"] else []
            if state["training_seconds"] >= state["next_record_seconds"]:
                reasons.append("time")
                while state["training_seconds"] >= state["next_record_seconds"]:
                    state["next_record_seconds"] += recording["snapshot_seconds"]
            if not state["iteration_1050_recorded"] and iteration == 1050:
                state["iteration_1050_recorded"] = True
                reasons.append("historical_iteration_1050")
            if not state["node_15m_recorded"] and solver._nodes_touched >= 15_000_000:
                state["node_15m_recorded"] = True
                reasons.append("first_block_crossing_15m_nodes")
            if final or pilot_stop:
                reasons.append("training_budget" if final else "pilot")
            if reasons:
                record_policy(solver, state, out, config, reasons)
            status = "complete" if final else "pilot_complete" if pilot_stop else "running"
            summary = dict(experiment_id=EXPERIMENT_ID, seed=seed, smoke=smoke,
                status=status, requested_training_hours=training_hours,
                iteration=iteration, nodes_touched=int(solver._nodes_touched),
                training_hours=state["training_seconds"] / 3600,
                total_training_seconds=state["training_seconds"],
                evaluation_seconds=state["evaluation_seconds"],
                session_elapsed_seconds=time.perf_counter() - session_start,
                resume_count=state["resume_count"],
                buffer_sizes=[len(solver._strategy_memories),
                              *[len(b) for b in solver._advantage_memories]],
                policy_training_events=int(solver._policy_training_events),
                latest_policy=state["policies"][-1])
            write_csv(out / "training_diagnostics.csv", state["diagnostics"])
            write_json(out / "training_summary.json", summary)
            full = final or pilot_stop or state["training_seconds"] >= state["next_full_seconds"]
            if full:
                while state["training_seconds"] >= state["next_full_seconds"]:
                    state["next_full_seconds"] += recording["full_checkpoint_seconds"]
                save_checkpoint(checkpoint, solver, state, config, prov)
                write_json(out / "checkpoints/latest.json", summary)
            metadata["status"] = status
            write_json(out / "experiment_metadata.json", metadata)
            sync_outputs(out, sync_uri, full=full)
            LOGGER.info("seed=%s iteration=%s hours=%.4f nodes=%s status=%s",
                        seed, iteration, summary["training_hours"], solver._nodes_touched, status)
            if final or pilot_stop:
                return summary
    except Exception:
        metadata["status"] = "failed"
        write_json(out / "experiment_metadata.json", metadata)
        LOGGER.exception("Failed; the last complete recovery checkpoint is retained")
        raise
    finally:
        solver.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--training-hours", type=float, default=TRAINING_HOURS)
    parser.add_argument("--torch-threads", type=int, choices=(1,), default=1)
    parser.add_argument("--backend", choices=("ray", "serial"), default="ray",
                        help="Serial worker reference is allowed only with --smoke")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-blocks", type=int)
    parser.add_argument("--sync-uri")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with memory_monitor(args.output_dir):
        print(json.dumps(train(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
