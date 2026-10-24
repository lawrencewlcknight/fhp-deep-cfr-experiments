"""Rich-input equality, leakage, learner transport and artifact contracts."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from deep_cfr_poker.rich_ae import make_encoder, encoder_from_metadata, provenance, ENCODER_ID
from deep_cfr_poker.rich_ae.game import load_fhp_game

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/rich_ae_ucv_exp38.json").read_text())

@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    yield
    torch.set_num_threads(before)

def test_matches_pinned_ucv_player_and_critic_inputs_exactly():
    enc = make_encoder()
    assert enc.metadata() == FIXTURE["metadata"]
    assert provenance()["commit"] == FIXTURE["source_commit"]
    for row in FIXTURE["states"]:
        state = load_fhp_game().new_initial_state()
        for action in row["history"]:
            state.apply_action(action)
        for player in (0, 1):
            np.testing.assert_array_equal(enc.information_state(state, player), np.asarray(row["player"][player], np.float32))
        np.testing.assert_array_equal(enc.full_state(state), np.asarray(row["critic"], np.float32))
    assert encoder_from_metadata(enc.metadata()).metadata() == enc.metadata()
    with pytest.raises(ValueError):
        encoder_from_metadata(dict(enc.metadata(), opponent_prior="actual hidden cards"))

def test_player_inputs_do_not_leak_opponent_cards_and_are_suit_invariant():
    enc = make_encoder()
    histories = [[48,45,3,7,1,1,24,30,34], [48,45,9,11,1,1,24,30,34]]
    states = []
    for history in histories:
        state = load_fhp_game().new_initial_state()
        for action in history: state.apply_action(action)
        states.append(state)
    np.testing.assert_array_equal(enc.information_state(states[0],0),enc.information_state(states[1],0))
    assert not np.array_equal(enc.full_state(states[0]),enc.full_state(states[1]))
    permutation = [2,0,3,1]
    state = load_fhp_game().new_initial_state()
    for action in histories[0]:
        state.apply_action(action//4*4+permutation[action%4] if state.is_chance_node() else action)
    for player in (0,1):
        np.testing.assert_array_equal(enc.information_state(states[0],player),enc.information_state(state,player))
    np.testing.assert_array_equal(enc.full_state(states[0]),enc.full_state(state))

from experiments.fhp.exp8_sd_cfr_rich_ae_48h import config, train
from experiments.fhp.exp6_sd_cfr_parallel_48h import config as baseline
from deep_cfr_poker.sd_cfr_parallel import ParallelStructuredSingleDeepCFRSolver
from deep_cfr_poker.sd_cfr_rich_ae import RichAEAdvantageReservoirBuffer
from deep_cfr_poker.sd_cfr_disk import DiskArchiveReader, DiskSampledPolicy
from deep_cfr_poker.fhp_features import encoder_from_metadata as load_encoder

def test_only_representation_changes_and_native_mixture_is_preserved():
    for smoke in (False,True):
        cfg = config.solver_config(smoke)
        assert cfg.pop("feature_encoder_id") == ENCODER_ID
        assert cfg == baseline.solver_config(smoke)
        assert cfg["policy_training_mode"] == "disabled"
    assert config.SEEDS == (0,1,2)
    assert config.SECONDS[-1] == 48*3600
    for seed in config.SEEDS:
        assert config.execution_config(seed) == baseline.execution_config(seed)
    assert load_encoder(config.FEATURE_ENCODER_METADATA).metadata() == make_encoder().metadata()
    assert load_encoder(baseline.FEATURE_ENCODER_METADATA).metadata() == baseline.FEATURE_ENCODER_METADATA

def test_lossless_codec_including_negative_continuous_features_and_state_roundtrip():
    codec = RichAEAdvantageReservoirBuffer(128,info_state_size=231,num_actions=3)
    x = np.asarray([row["player"][0] for row in FIXTURE["states"]],np.float32)
    x[0,183:] = np.linspace(-17.25,39.125,48,dtype=np.float32)
    packed = codec._pack(x)
    assert packed.shape == (len(x),238) and packed.dtype == np.uint8
    np.testing.assert_array_equal(codec._unpack(packed),x)
    batch = dict(info_states=x,iterations=np.arange(len(x),dtype=np.int32)+1,
                 targets=np.zeros((len(x),3),np.float32))
    codec.add_batch(batch)
    restored = RichAEAdvantageReservoirBuffer(128,info_state_size=231,num_actions=3)
    restored.load_state_dict(codec.state_dict())
    np.testing.assert_array_equal(restored.as_batch()["info_states"],x)
    for bad in (np.full(231,np.nan),np.zeros(230)):
        with pytest.raises(ValueError): codec._pack(bad)

def test_training_worker_and_full_archive_reload(tmp_path,monkeypatch):
    execution = config.execution_config
    monkeypatch.setattr(config,"execution_config",lambda seed: dict(execution(seed),parallel_backend="serial"))
    worker = train.run_worker(tmp_path,0,smoke=True)
    manifest = json.loads((worker/"run_manifest.json").read_text())
    assert config.checkpoint_hours(manifest) == config.HOURS
    rows = json.loads((worker/"checkpoint_manifest.json").read_text())
    assert len(rows) == 8 and (worker/"training_state/manifest.json").exists()
    reader = DiskArchiveReader(worker/rows[-1]["path"],load_fhp_game())
    assert reader.feature_encoder.metadata() == make_encoder().metadata()
    policy = DiskSampledPolicy(reader); policy.begin_episode(seed=91)
    state = load_fhp_game().new_initial_state()
    for action in FIXTURE["states"][1]["history"]: state.apply_action(action)
    assert sum(policy.action_probabilities(state).values()) == pytest.approx(1)
    state_meta = json.loads((worker/"training_state/manifest.json").read_text())
    assert all(b["feature_count"] == 231 for b in state_meta["buffers"])
    assert all(b["feature_encoding"] == RichAEAdvantageReservoirBuffer.feature_encoding for b in state_meta["buffers"])
    from deep_cfr_poker.sd_cfr_training_state import load_training_state
    restored, _ = load_training_state(worker/"training_state/manifest.json",tmp_path/"restored/archive")
    try:
        assert restored.feature_encoder.metadata() == make_encoder().metadata()
        restored._start_workers()
        assert all(w.solver.feature_encoder.policy_size == 231 for w in restored._workers)
    finally: restored.close()
    with pytest.raises(ValueError,match="Non-empty"): train.run_worker(tmp_path,0,smoke=True)

def test_cloud_plan_has_only_six_hour_exports_three_fresh_workers_and_no_paid_league():
    result = subprocess.run([sys.executable,"-S",str(ROOT/"gcp/exp8_sd_cfr_rich_ae_48h_batch.py"),"dry-run",
        "--project","test","--region","europe-west1","--bucket","gs://test","--service-account","runner@test",
        "--repo-ref","a"*40,"--run-id","sd8-test"],check=True,text=True,capture_output=True)
    jobs = json.loads(result.stdout)
    assert set(jobs) == {"controller","smoke","train","aggregate"}
    for stage,job in jobs.items():
        group=job["taskGroups"][0];script=group["taskSpec"]["runnables"][0]["script"]["text"]
        subprocess.run(["bash","-n"],input=script,text=True,check=True)
        if stage=="train":
            assert group["taskCount"] == group["parallelism"] == 3
            assert "--resume-state" not in script
            assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-standard-16"
    subprocess.run(["bash","-n",str(ROOT/"gcp/run_exp8_sd_cfr_rich_ae_48h.sh")],check=True)

@pytest.mark.skipif(os.environ.get("RUN_RAY_SD_CFR_TESTS") != "1",reason="cloud real-Ray gate")
def test_real_ray_rich_training_policy_and_state(tmp_path):
    from experiments.fhp.exp2_sd_cfr_24h.evaluate import checkpoint_index
    train.run_worker(tmp_path,0,smoke=True)
    assert len(checkpoint_index(tmp_path,smoke=True,experiment=config)) == 8
