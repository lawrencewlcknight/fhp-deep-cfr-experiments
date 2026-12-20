"""SD6 transfer: strategy collection, feature-aware evaluation and recovery."""
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import tarfile

import numpy as np
import pytest
import torch

from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker.paper_fhp_evaluation import load_evaluation_policy
from deep_cfr_poker.replay import CompactStrategyReservoirBuffer
from deep_cfr_poker.sd_cfr_parallel import isolated_rng, phase_seed
from deep_cfr_poker.seeding import set_seed
from deep_cfr_poker.snapshots import LoadedPolicy
from deep_cfr_poker.structured_deep_cfr import (
    StructuredDeepCFRSolver, DeepCFRTraversalWorker, StructuredStrategyReservoirBuffer,
)
from experiments.fhp.deep_cfr_sd6_72h.config import build_config, make_solver, REFERENCE, RECORDING
from experiments.fhp.deep_cfr_sd6_72h.run import train, save_checkpoint, restore_checkpoint, provenance
from gcp.deep_cfr_sd6_fhp_72h_batch import build_job, prepare_source
from tests.test_selected_fhp_72h import equal


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_configuration_transfers_sd6_and_enables_the_deep_cfr_policy():
    from experiments.fhp.exp6_sd_cfr_parallel_48h.config import solver_config, execution_config
    assert REFERENCE["solver_config"] == json.loads(json.dumps(solver_config()))
    assert REFERENCE["execution_config"] == execution_config(0)
    config = build_config()
    assert config == {**REFERENCE["solver_config"], "num_iterations": 50,
                      "collect_strategy_replay": True, "policy_training_mode": "intermittent"}
    assert config["advantage_network_layers"] == [32] * 8
    assert config["policy_network_layers"] == [32, 32]
    assert config["num_traversals"] == 320
    assert config["memory_capacity"] == 5_000_000
    assert REFERENCE["feature_encoder"]["id"] == "fhp_lossless_suit_canonical_v1"


def test_worker_keeps_every_strategy_and_advantage_row_and_preserves_rng():
    config = build_config(True)
    set_seed(1234)
    with make_solver(load_fhp_game(), config, backend="serial") as central:
        worker = DeepCFRTraversalWorker(worker_index=2, **central._worker_kwargs)
        before = copy.deepcopy(central.extract_full_model()["rng_state"])
        weights = central._weight_transport.snapshot()
        row = worker.collect(8, 1, weights, 1)
        equal(before, central.extract_full_model()["rng_state"])
        reference = StructuredDeepCFRSolver(**{**config, "memory_capacity": 10000})
        for network, state in zip(reference._advantage_networks, central._advantage_networks):
            network.load_state_dict(state.state_dict())
        with isolated_rng(phase_seed(1234, 1, 1, 2)):
            reference._collect_traversals_for_player(1)
        for buffer, key, count in ((reference.advantage_buffers[1], "chunks", "rows"),
                                   (reference.strategy_buffer, "strategy_chunks", "strategy_rows")):
            packed = {name: np.concatenate([c[name] for c in row[key]])
                      for name in ("info_states", "iterations", "targets")}
            packed["info_states"] = buffer._unpack(packed["info_states"])
            equal(packed, buffer.as_batch())
            assert row[count] == buffer.add_calls > 1
        assert row["nodes_touched"] == reference._nodes_touched
        assert all(len(c) == 0 for c in [*worker.collectors, worker.strategy_collector])
        assert worker.strategy_collector.codec.capacity == 1
        assert not hasattr(worker.solver, "archive")

        # Packed strategy replay must preserve scalar Algorithm R, its RNG
        # consumption, float32 targets and decoded minibatches exactly.
        outcomes = []
        for cls in (CompactStrategyReservoirBuffer, StructuredStrategyReservoirBuffer):
            random.seed(71)
            b = cls(7, info_state_size=183, num_actions=3)
            for sample in reference.strategy_buffer:
                b.add(sample)
            outcomes.append((b.as_batch(), b.sample_batch(4), b.add_calls, random.getstate()))
        equal(*outcomes)


def test_recovery_matches_continuous_training_including_policy_and_empty_state(tmp_path):
    config = build_config(True)
    config.update(memory_capacity=17)
    set_seed(1234)
    with make_solver(load_fhp_game(), config, backend="serial") as direct:
        prov = provenance()
        path = tmp_path / "latest.pt"
        save_checkpoint(path, direct, {"seed": 1234, "recording": RECORDING}, config, prov)
        initial = copy.deepcopy(direct.extract_full_model())
        direct.solve()
        direct.solve()
        expected = copy.deepcopy(direct.extract_full_model())
        assert direct._policy_training_events == 2
        assert not all(torch.equal(value, initial["policy_state_dict"][key])
                       for key, value in expected["policy_state_dict"].items())
    with make_solver(load_fhp_game(), config, backend="serial") as first:
        restore_checkpoint(path, first, seed=1234, config=config, prov=prov, recording=RECORDING)
        equal(initial, first.extract_full_model())
        first.solve()
        save_checkpoint(path, first, {"seed": 1234, "recording": RECORDING}, config, prov)
    with make_solver(load_fhp_game(), config, backend="serial") as second:
        restore_checkpoint(path, second, seed=1234, config=config, prov=prov, recording=RECORDING)
        second.solve()
        equal(expected, second.extract_full_model())
        assert all(b.add_calls > b.capacity for b in [second.strategy_buffer, *second.advantage_buffers])
        bad = copy.deepcopy(expected)
        bad["feature_encoder"]["id"] = "rich_future_encoder"
        with pytest.raises(ValueError, match="feature encoder"):
            second.load_full_model(bad)
        bad = copy.deepcopy(expected)
        bad["parallel_execution"]["run_seed"] = 2025
        with pytest.raises(ValueError, match="parallel execution"):
            second.load_full_model(bad)


def test_feature_aware_snapshots_match_live_policy_on_both_streets(tmp_path):
    game = load_fhp_game()
    set_seed(1234)
    with make_solver(game, build_config(True), backend="serial") as solver:
        solver.solve()
        path = tmp_path / "policy.pt"
        solver.save_policy_snapshot(path, seed=1234, target_iteration=2, solver_config=build_config(True))
        with isolated_rng():
            policies = [load_evaluation_policy(path, game), LoadedPolicy(game, path)]
        decisions = 0
        for _ in range(10):
            state = game.new_initial_state()
            while not state.is_terminal():
                if state.is_chance_node():
                    state.apply_action(random.choice(state.chance_outcomes())[0])
                else:
                    expected = solver.action_probabilities(state)
                    for policy in policies:
                        actual = policy.action_probabilities(state)
                        assert actual.keys() == expected.keys()
                        np.testing.assert_allclose(list(actual.values()), list(expected.values()), rtol=1e-6, atol=1e-7)
                    decisions += 1
                    state.apply_action(1)  # Always check/call to reach the flop.
        assert decisions >= 40
        payload = torch.load(path, weights_only=False)
        payload["feature_encoder"]["id"] = "unknown"
        torch.save(payload, path)
        with pytest.raises(ValueError, match="encoder"):
            load_evaluation_policy(path, game)


@pytest.mark.parametrize("bad", ["strategy_count", "strategy_nan", "strategy_probability"])
def test_bad_strategy_payload_fails_before_any_replay_mutation(bad, monkeypatch):
    original = DeepCFRTraversalWorker.collect
    def corrupt(worker, *args):
        row = original(worker, *args)
        if worker.worker_index == 1:
            if bad == "strategy_count":
                row["strategy_rows"] += 1
            else:
                row["strategy_chunks"][0]["targets"][0, 0] = np.nan if bad == "strategy_nan" else -1
        return row
    monkeypatch.setattr(DeepCFRTraversalWorker, "collect", corrupt)
    with make_solver(load_fhp_game(), build_config(True), backend="serial") as solver:
        with pytest.raises(RuntimeError):
            solver.solve()
        assert all(b.add_calls == 0 for b in [solver.strategy_buffer, *solver.advantage_buffers])
        assert solver._closed


def test_runner_budget_and_recovery_keep_evaluation_out_of_training_rng(tmp_path):
    out, direct = tmp_path / "resume", tmp_path / "direct"
    pilot = train(output_dir=out, seed=1234, smoke=True, max_blocks=1, backend="serial")
    final = train(output_dir=out, seed=1234, smoke=True, resume=True, backend="serial",
                  training_hours=pilot["training_hours"] + 1e-12)
    assert final["status"] == "complete" and final["iteration"] == 4
    train(output_dir=direct, seed=1234, smoke=True, max_blocks=2, backend="serial")
    equal(torch.load(out / "checkpoints/latest.pt", weights_only=False)["solver"],
          torch.load(direct / "checkpoints/latest.pt", weights_only=False)["solver"])
    metadata = json.loads((out / "experiment_metadata.json").read_text())
    assert metadata["input_size"] == 183
    assert metadata["parallel_execution"]["workers"] == 8
    assert metadata["experiment_id"] == 14
    rows = json.loads((out / "policy_inventory.json").read_text())
    assert all(row["iterations_since_policy_train"] == 0 for row in rows)
    with pytest.raises(ValueError, match="requires the Ray"):
        train(output_dir=tmp_path / "bad", seed=1234, backend="serial")


def test_cloud_job_is_one_sd6_vm_in_us_with_72_hours_and_ray_preflight(tmp_path):
    job = build_job(source_uri="gs://test/source.tar.gz", source_sha256="a" * 64,
                    output_uri="gs://test/exp14")
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 16000, "memoryMib": 60000}
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-standard-16"
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    for text in ("SEEDS=(1234)", "--torch-threads 1", "--training-hours 72",
                 "RUN_RAY_DEEP_CFR_TESTS=1", "--if-generation-match=0", "experiment14_source_manifest.json"):
        assert text in script
    for kind in ("smoke", "pilot"):
        alternate = build_job(source_uri="gs://test/source.tar.gz", source_sha256="a" * 64,
                              output_uri="gs://test/test", kind=kind)
        subprocess.run(["bash", "-n"], input=alternate["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"], text=True, check=True)


def test_source_bundle_includes_adaptation_and_excludes_untracked_thesis(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("Source archive generation requires a Git checkout")
    archive = tmp_path / "source.tar.gz"
    assert len(prepare_source(root, archive)) == 64
    with tarfile.open(archive) as bundle:
        names = bundle.getnames()
        assert "experiment14_source_manifest.json" in names
        for relative in ("deep_cfr_poker/structured_deep_cfr.py", "deep_cfr_poker/sd_cfr_parallel.py",
                         "deep_cfr_poker/snapshots.py", "fhp_evaluation/loaders.py",
                         "experiments/fhp/deep_cfr_sd6_72h/sd6_reference.json"):
            assert bundle.extractfile(relative).read() == (root / relative).read_bytes()
        assert not any(n.startswith(("thesis_artifacts/", "docs/thesis/", "cloud_outputs/")) for n in names)


@pytest.mark.skipif(os.environ.get("RUN_RAY_DEEP_CFR_TESTS") != "1",
                    reason="Real eight-actor Ray integration; enabled in cloud preflight")
def test_eight_real_ray_actors_match_serial_worker_reference():
    import ray
    assert not ray.is_initialized()
    results = []
    for backend in ("serial", "ray"):
        set_seed(1234)
        with make_solver(load_fhp_game(), build_config(True), backend=backend) as solver:
            solver.solve()
            if backend == "ray":
                assert all(r["torch_threads"] == 1 for r in ray.get([w.ping.remote() for w in solver._workers]))
            result = copy.deepcopy(solver.extract_full_model())
            result.pop("parallel_execution")  # Backend identity is intentionally different.
            results.append(result)
        assert not ray.is_initialized()
    equal(*results)
