#!/usr/bin/env python3
"""Smoke-gated three-seed training; expensive match evaluation is separate."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcp import exp2_sd_cfr_24h_batch as base

EXPERIMENT = dict(number=8, hours=48, module="experiments.fhp.exp8_sd_cfr_rich_ae_48h",
    algorithm_id="rich_ae_uniform_sd_cfr_48h", batch_script="gcp/exp8_sd_cfr_rich_ae_48h_batch.py",
    test_file="tests/test_exp8_rich_ae.py", extra_test_files=("tests/test_sd_cfr_training_state.py",),
    parallel_smoke=True, final_training_state=True, fresh_only=True, default_lbr="0",
    stages=("smoke", "train", "aggregate"), train_max_seconds=72 * 3600,
    training_resources=dict(machine_type="n2-standard-16", cpu_milli=16000, memory_mib=60000))

def build_job(args, stage):
    args.experiment = EXPERIMENT
    return base.build_job(args, stage)

if __name__ == "__main__":
    base.main(experiment=EXPERIMENT)
