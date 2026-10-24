"""Fresh training only; reuse the native archive, clock and final-state writer."""
import argparse
from deep_cfr_poker.sd_cfr_parallel import ParallelStructuredSingleDeepCFRSolver
from experiments.fhp.exp2_sd_cfr_24h.train import run_worker as native_worker
from . import config

def run_worker(output_root, seed, *, smoke=False, remote_uri=None):
    return native_worker(output_root, seed, smoke=smoke, remote_uri=remote_uri,
        experiment=config, solver_class=ParallelStructuredSingleDeepCFRSolver)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", required=True)
    p.add_argument("--seed", type=int, choices=config.SEEDS, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--remote-uri")
    a = p.parse_args()
    run_worker(a.output_root, a.seed, smoke=a.smoke, remote_uri=a.remote_uri)

if __name__ == "__main__":
    main()
