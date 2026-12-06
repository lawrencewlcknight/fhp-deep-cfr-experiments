"""Cohort membership, unchanged training protocol and isolated seed outputs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gcp import deep_cfr_paper_fhp_additional_seeds_72h_batch as extension
from gcp import deep_cfr_paper_fhp_72h_batch as baseline
from experiments.fhp.deep_cfr_paper_fhp_72h_additional_seeds import config


def arguments(*extra):
    return extension.make_parser().parse_args([
        '--output', 'job.json', '--run-id', 'fhp-exp12-test', *extra,
    ])


def script(job):
    return job['taskGroups'][0]['taskSpec']['runnables'][0]['script']['text']


def test_exactly_four_missing_seeds_with_original_resources_and_training_budget():
    job = extension.build_job(arguments())
    group = job['taskGroups'][0]
    assert group['taskCount'] == group['parallelism'] == 4
    assert group['taskCountPerNode'] == 1
    assert 'SEEDS=(2025 31415 27182 16180)' in script(job)
    assert '--training-hours 72.0 --device cpu --torch-num-threads 8' in script(job)
    call = script(job).rsplit('python -m ', 1)[1]
    assert call.startswith(config.TRAINING_MODULE + ' train')
    assert '--resume' not in call and '--smoke' not in call and '--max-iterations' not in call
    old_args = baseline.make_parser().parse_args([
        '--output', 'old.json', '--run-id', 'old-reference',
        '--source-archive-uri', config.SOURCE_ARCHIVE_URI,
        '--source-archive-sha256', config.SOURCE_ARCHIVE_SHA256,
    ])
    original = baseline.build_job(old_args)
    old_spec = original['taskGroups'][0]['taskSpec']
    for key in ('computeResource', 'maxRunDuration', 'maxRetryCount'):
        assert group['taskSpec'][key] == old_spec[key]
    assert job['allocationPolicy'] == original['allocationPolicy']
    assert config.COMPLETE_COHORT_SEEDS == (1234, 2025, 31415, 27182, 16180)
    assert job['labels']['experiment'] == 'fhp-deep-cfr-exp12-seeds'


def test_original_archive_environment_and_cohort_are_pinned():
    text = script(extension.build_job(arguments()))
    assert config.SOURCE_ARCHIVE_URI in text
    assert config.SOURCE_ARCHIVE_SHA256 in text
    assert config.REFERENCE_ENVIRONMENT_URI in text
    assert 'reference_environment_requirements.txt' in text
    assert 'reference_environment.json' in text
    assert '"experiment": 10' in text  # Preserve original trainer provenance.
    assert '"cohort"' in text and '"experiment_id": 12' in text
    assert config.ORIGINAL_RUN_ID in text
    assert 'git clone' not in text
    assert '--if-generation-match=0' in text
    assert config.cohort_metadata()['additional_seeds'] == [2025,31415,27182,16180]


@pytest.mark.parametrize('extra', [('--seeds','1234'), ('--seeds','2025,1234'),
    ('--seeds','0'), ('--parallelism','5'), ('--parallelism','0'),
    ('--run-id',config.ORIGINAL_RUN_ID), ('--kind','smoke','--resume'),
    ('--max-wall-hours','72')])
def test_rejects_existing_seed_and_invalid_extension_settings(extra):
    with pytest.raises(ValueError):
        extension.build_job(arguments(*extra))


def test_duplicate_seeds_rejected_by_cli():
    with pytest.raises(argparse.ArgumentTypeError):
        baseline.parse_seeds('2025,2025')


@pytest.mark.parametrize('extra', [(), ('--kind','smoke'),
    ('--seeds','31415,16180','--resume','--parallelism','1')])
def test_generated_shell_valid_for_training_smoke_and_selected_recovery(extra):
    job = extension.build_job(arguments(*extra))
    text = script(job)
    subprocess.run(['bash','-n'],input=text,text=True,check=True)
    if '--resume' in extra:
        assert job['taskGroups'][0]['taskCount'] == 2
        assert job['taskGroups'][0]['parallelism'] == 1
        assert 'SEEDS=(31415 16180)' in text
        assert '--sync-uri "$REMOTE_TASK" --resume' in text
        assert '-r "$OUTPUT_DIR/environment_requirements.txt"' in text
    elif '--kind' in extra:
        assert job['taskGroups'][0]['taskCount'] == 1
        assert 'SEEDS=(2025)' in text
        assert '--smoke' in text and '--training-hours 1e-05' in text


def test_direct_cli_only_writes_job_without_submitting(tmp_path):
    destination = tmp_path/'job.json'
    entry = Path(extension.__file__).resolve()
    result = subprocess.run([sys.executable,str(entry),'--run-id','fhp-exp12-cli',
                             '--output',str(destination)],capture_output=True,text=True,check=True)
    assert 'no job has been submitted' in result.stdout
    assert json.loads(destination.read_text())['taskGroups'][0]['taskCount'] == 4


def test_four_seed_smoke_produces_independent_resumable_runs(tmp_path):
    from experiments.fhp.deep_cfr_paper_fhp_72h.run import run_training
    networks = []
    for seed in config.ADDITIONAL_SEEDS:
        output = tmp_path/f'seed_{seed}'
        result = run_training(output_dir=output,seed=seed,smoke=True,training_hours=1e-12)
        assert result['status'] == 'complete' and result['iteration'] == 1
        saved = torch.load(output/'checkpoints/latest.pt',weights_only=False,map_location='cpu')
        assert saved['run']['seed'] == seed and saved['run']['resume_count'] == 0
        assert saved['run']['sessions'][0]['resume'] is False
        snapshot = torch.load(output/result['policy_snapshot_path'],weights_only=False,map_location='cpu')
        assert snapshot['seed'] == seed
        networks.append(torch.cat([value.flatten() for value in snapshot['policy_state_dict'].values()]))
        rows = json.loads((output/'analysis/checkpoint_metrics.json').read_text())
        assert rows and all(row['seed']==seed for row in rows)
    assert not (tmp_path/'seed_1234').exists()
    for index, left in enumerate(networks):
        for right in networks[index+1:]:
            assert not torch.equal(left,right)
