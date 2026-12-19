"""Experiment 33 transfer, schedule equivalence, recovery and cloud resources."""
import copy
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import pytest
import torch

from deep_cfr_poker.experiment_utils import make_solver
from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker.paper_fhp_evaluation import load_evaluation_policy
from deep_cfr_poker.seeding import set_seed
from experiments.fhp.deep_cfr_selected_72h.config import build_config, RECORDING, REFERENCE, SEEDS
from experiments.fhp.deep_cfr_selected_72h.run import (
    isolated_rng, train, save_checkpoint, restore_checkpoint, provenance,
)
from gcp.deep_cfr_selected_fhp_72h_batch import build_job, prepare_source


def equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b)
    else:
        assert a == b


def test_transfer_changes_only_game_and_experiment_diagnostics():
    expected = copy.deepcopy(REFERENCE["config"])
    expected.update(game_name="FHP", experiment_name="deep_cfr_selected_fhp_72h",
                    compute_exploitability=False)
    expected.pop("average_policy_value_target")
    expected.pop("exploitability_threshold")
    assert build_config() == expected
    assert expected["num_iterations"] == 50
    assert expected["policy_network_layers"] == [32, 32]
    assert expected["advantage_network_layers"] == [32] * 8
    assert expected["memory_capacity"] == 5_000_000
    assert REFERENCE["source_run"] == "exp33-compact36h-160c51c-r1-train"


@pytest.mark.parametrize("seed", SEEDS)
def test_fhp_blocking_and_restart_match_uninterrupted_updates(tmp_path, seed):
    torch.set_num_threads(1)
    config = build_config(smoke=True)
    config.update(num_iterations=100, policy_network_train_every=10,
                  evaluation_interval=25, num_traversals=1)
    set_seed(seed)
    continuous = make_solver(load_fhp_game(), config)
    full = continuous.solve()
    expected = copy.deepcopy(continuous.extract_full_model())
    assert full.diagnostics["iteration"] == [25, 50, 75, 100]
    assert continuous._policy_training_events == 10
    config["num_iterations"] = 50
    set_seed(seed)
    split = make_solver(load_fhp_game(), config)
    first = split.solve()
    prov = provenance()
    save_checkpoint(tmp_path / "latest.pt", split,
                    {"seed": seed, "recording": RECORDING}, config, prov)
    resumed = make_solver(load_fhp_game(), config)
    restore_checkpoint(tmp_path / "latest.pt", resumed, seed=seed, config=config,
                       prov=prov, recording=RECORDING)
    second = resumed.solve()
    assert first.diagnostics["iteration"] + second.diagnostics["iteration"] == [25, 50, 75, 100]
    equal(expected, resumed.extract_full_model())
    for buffer in (resumed.strategy_buffer, *resumed.advantage_buffers):
        assert buffer.add_calls > buffer.capacity  # Exercise replacement, not just append.


def test_initial_checkpoint_restores_empty_replay_and_identical_learning(tmp_path):
    torch.set_num_threads(1)
    config = build_config(smoke=True)
    set_seed(1234)
    original = make_solver(load_fhp_game(), config)
    initial = copy.deepcopy(original.extract_full_model())
    prov = provenance()
    path = tmp_path / "initial.pt"
    save_checkpoint(path, original, {"seed": 1234, "recording": RECORDING}, config, prov)
    original.solve()
    expected = copy.deepcopy(original.extract_full_model())
    restored = make_solver(load_fhp_game(), config)
    restore_checkpoint(path, restored, seed=1234, config=config,
                       prov=prov, recording=RECORDING)
    equal(initial, restored.extract_full_model())
    restored.solve()
    equal(expected, restored.extract_full_model())


def test_time_budget_resume_and_sampled_evaluation(tmp_path):
    out, direct = tmp_path / "resumed", tmp_path / "direct"
    pilot = train(output_dir=out, seed=1234, smoke=True, max_blocks=1, torch_threads=1)
    assert pilot["status"] == "pilot_complete" and pilot["iteration"] == 2
    final = train(output_dir=out, seed=1234, smoke=True, resume=True,
                  training_hours=pilot["training_hours"] + 1e-12, torch_threads=1)
    assert final["status"] == "complete" and final["iteration"] == 4
    train(output_dir=direct, seed=1234, smoke=True, max_blocks=2, torch_threads=1)
    a = torch.load(out / "checkpoints/latest.pt", weights_only=False)
    b = torch.load(direct / "checkpoints/latest.pt", weights_only=False)
    equal(a["solver"], b["solver"])
    rows = json.loads((out / "analysis/checkpoint_metrics.json").read_text())
    assert [row["iteration"] for row in rows] == [2, 4]
    assert all(row["iterations_since_policy_train"] == 0 for row in rows)
    assert not any("exploitability" in row or "nash_conv" in row for row in rows)
    evaluation = json.loads((out / rows[-1]["evaluation_path"]).read_text())
    assert evaluation["base_seed"] == 928371
    assert evaluation["num_deal_pairs_per_opponent"] == 2
    assert "not exploitability" in evaluation["metric"]
    assert all(result["policy_a"] == "deep_cfr_selected_fhp_72h" for result in evaluation["results"])
    game = load_fhp_game()
    with isolated_rng():
        policy = load_evaluation_policy(out / rows[-1]["policy_snapshot_path"], game)
    state = game.new_initial_state()
    while state.is_chance_node():
        state.apply_action(state.chance_outcomes()[0][0])
    probabilities = policy.action_probabilities(state)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert set(probabilities) == set(state.legal_actions())
    with pytest.raises(FileExistsError):
        train(output_dir=out, seed=1234, smoke=True)
    with pytest.raises(ValueError, match="seed"):
        train(output_dir=out, seed=2025, smoke=True, resume=True, torch_threads=1)
    with pytest.raises(ValueError, match="fixed 72"):
        train(output_dir=tmp_path / "wrong", seed=1234, training_hours=36)


def test_cloud_resources_single_seed_default_and_explicit_extensions(tmp_path):
    kwargs = dict(source_uri="gs://test/source.tar.gz", source_sha256="a" * 64,
                  output_uri="gs://test/exp13")
    job = build_job(**kwargs)
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 1
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 8000, "memoryMib": 60000}
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "604800s"
    assert job["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy == dict(machineType="n2-highmem-8", provisioningModel="STANDARD",
                          bootDisk={"sizeGb": 200, "type": "pd-balanced"})
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "SEEDS=(1234)" in script
    assert "--torch-threads 8" in script and "--training-hours 72" in script
    assert "--max-blocks" not in script and "--smoke" not in script
    assert "--if-generation-match=0" in script
    assert "requirements-cloud.txt" in script
    assert "REMOTE_TASK=gs://test/exp13/seed_$SOURCE_SEED" in script
    previous_region = build_job(**kwargs, region="europe-west1")
    assert previous_region["allocationPolicy"]["location"] == {"allowedLocations": ["regions/europe-west1"]}
    for kind in ("smoke", "pilot"):
        test_job = build_job(**kwargs, kind=kind)
        assert test_job["taskGroups"][0]["taskCount"] == 1
        subprocess.run(["bash", "-n"], input=test_job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"],
                       text=True, check=True)
    resumed = build_job(**kwargs, resume=True, seeds=(2025,))
    assert resumed["taskGroups"][0]["taskCount"] == 1
    extension = build_job(**kwargs, seeds=(2025, 31415, 27182, 16180))
    extension_group = extension["taskGroups"][0]
    assert extension_group["taskCount"] == extension_group["parallelism"] == 4
    extension_script = extension_group["taskSpec"]["runnables"][0]["script"]["text"]
    assert "SEEDS=(2025 31415 27182 16180)" in extension_script
    assert "SEEDS=(1234" not in extension_script
    with pytest.raises(ValueError, match="distinct seeds"):
        build_job(**kwargs, seeds=(1234, 1234))


def test_source_archive_contains_reference_and_excludes_untracked_work(tmp_path):
    root = Path(__file__).resolve().parents[1]
    # A source checkout extracted on the VM has no .git. Archive generation is
    # tested locally; the VM verifies its pinned digest before extraction.
    if not (root / ".git").exists():
        pytest.skip("Source archive generation requires the local Git checkout")
    archive = tmp_path / "source.tar.gz"
    digest = prepare_source(root, archive)
    assert len(digest) == 64
    with tarfile.open(archive) as bundle:
        names = bundle.getnames()
        assert "experiments/fhp/deep_cfr_selected_72h/leduc_exp33_reference.json" in names
        assert "experiments/fhp/deep_cfr_selected_72h/requirements-cloud.txt" in names
        assert "experiment13_source_manifest.json" in names
        assert bundle.extractfile("deep_cfr_poker/replay.py").read() == (root / "deep_cfr_poker/replay.py").read_bytes()
        assert not any(name.startswith(("outputs/", "cloud_outputs/", "thesis_artifacts/"))
                       for name in names if name != "outputs/.gitkeep")
