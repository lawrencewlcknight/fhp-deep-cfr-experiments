"""Mandatory full-state continuation; no production fresh-start option."""
import argparse
from pathlib import Path

from deep_cfr_poker.sd_cfr_parallel import ParallelStructuredSingleDeepCFRSolver
from experiments.fhp.exp2_sd_cfr_24h.train import run_worker as native_worker
from . import config
from .source import validate_local


def run_worker(output_root, seed, *, resume_state, remote_uri=None):
    if seed not in config.SEEDS:
        raise ValueError("Expected seed 0, 1, or 2")
    resume_state = Path(resume_state).resolve()
    if resume_state.name != "manifest.json" or resume_state.parent.name != "training_state":
        raise ValueError("Expected a full training_state/manifest.json, not policy weights")
    validate_local(resume_state.parent.parent, seed)
    return _continue(output_root, seed, resume_state, remote_uri=remote_uri)


def _continue(output_root, seed, resume_state, *, remote_uri=None, smoke=False):
    # Shared by production and synthetic smoke tests; smoke is not a CLI option.
    return native_worker(output_root, seed, resume_state=resume_state, smoke=smoke,
                         additional_hours=config.ADDITIONAL_HOURS,
                         remote_uri=remote_uri, experiment=config,
                         solver_class=ParallelStructuredSingleDeepCFRSolver)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=config.SEEDS, required=True)
    parser.add_argument("--resume-state", type=Path, required=True)
    parser.add_argument("--remote-uri")
    args = parser.parse_args()
    run_worker(args.output_root, args.seed, resume_state=args.resume_state,
               remote_uri=args.remote_uri)


if __name__ == "__main__":
    main()
