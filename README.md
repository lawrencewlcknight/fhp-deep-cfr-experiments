# FHP Deep CFR Experiments

Future experiments use **`us-central1` for VMs and Batch jobs** and
**`europe-west1` for output storage**. The existing FHP output bucket is
`gs://praxis-citron-391817-fhp-deep-cfr-results` (`europe-west1`). Historical
job records retain the region in which each job was actually launched.

## Five-seed Deep CFR continuation (Experiment 17)

[Experiment 17](experiments/fhp/exp17_deep_cfr_continuation/README.md) resumes
the five paper-derived FHP learners from Experiments 10 and 12 in one Batch job.
Each seed trains for **24 additional active hours** from its own saved endpoint.
The analysis pairs the two endpoints for each seed and retains the full learning curves.

## SD-CFR direct play (Experiment 16)

[Experiment 16](experiments/fhp/exp16_sd_cfr_head_to_head/README.md) compares
the rich-input and Steinberger-aligned policies after 72 hours. Separate matches
against earlier policies from the same training run test the value of further
training, including the final twelve hours.

## Rich-input SD-CFR continuation (Experiment 15)

[Experiment 15](experiments/fhp/exp15_sd_cfr_rich_ae_72h/README.md) extends all
three original Experiment 8 seeds from 48 to **72 cumulative active hours**.
It restores the complete learner, optimizer, replay and policy history using
the original code and runtime, with new checkpoints at 54, 60, 66 and 72 hours.
The Batch preparation tool writes an immutable source bundle and three-seed job
specification without uploading or submitting them. Each continuation uses an
`n2-highcpu-16` VM (16 vCPUs, 16 GiB RAM) with a 14,000-MiB Batch memory request.

## Four-seed Deep CFR extension (Experiment 12)

The [additional-seed experiment](experiments/fhp/deep_cfr_paper_fhp_72h_additional_seeds/README.md)
adds seeds **2025, 31415, 27182 and 16180** to Experiment 10's existing seed 1234.
Each new learner trains from scratch for 72 active hours using the original
source archive, recorded package versions, learning settings and evaluation
schedule. The dedicated batch generator defaults to four `n2-highmem-8` VMs
and excludes seed 1234. It writes a job specification without submitting it.

## Author-configured SD-CFR reference (Experiment 11)

The new [72-hour reference experiment](experiments/fhp/single_deep_cfr_steinberger_reference_72h/README.md)
transfers Steinberger's released 5-FHP learner settings to the **same three-card,
fixed-limit FHP game used throughout this repository**. It preserves the author's
192/64 network, twenty independent replay shards per player, fresh-network
fitting, central gradient updates and full linearly weighted policy history.
The game adaptation is explicit; this is not an identical 5-FHP reproduction.

The default cohort contains five seeds, each on its own `n2-highmem-8` VM for
72 active training hours. Full recovery states and immutable policy-history
prefixes support continuation and comparisons at earlier budgets. The guide
includes source-pinned batch generation, validation, a full-recipe pilot and
duplicate-deal evaluation. Generating a batch file does not submit a cloud job.

## Shared policy evaluation

The **Experiment 6 strategic-position audit** evaluates the full 48-hour SD-CFR
mixtures and their 24-hour prefixes against five fixed rule opponents. A
full-archive profile precedes the separately reviewed pilot and three-seed
development stages. It does not compare algorithms or retrain policies. See
the [protocol and launch guide](docs/sd_exp6_strategic_audit.md).

A dedicated retrospective **SD-CFR internal league** evaluates the unresolved
Exp2/Exp3 representation comparison, Exp4/Exp5 parallel-traversal comparison,
Exp5/Exp6 repeatability, and Exp6/Exp7 final-policy selection. It uses all nine
cross-seed cells, duplicate deals, both seats and the complete historical
strategy mixtures, without retraining or LBR. See the
[internal head-to-head specification](experiments/fhp/retrospective_sd_cfr_internal_evaluation/README.md).

A dedicated evaluation-only workflow compares **SD-CFR Experiment 5 with
UCV-ESCHER Experiment 10 at 24 hours**, and **SD-CFR Experiment 6 with
UCV-ESCHER Experiment 16 at 48 hours**. It evaluates all nine cross-seed cells,
equal-time trajectories and prespecified approximate-node budgets while
retaining the full SD-CFR historical mixtures. See the
[cross-algorithm duration specification](experiments/fhp/retrospective_sd_ucv_duration_evaluation/README.md).

Conventional FHP snapshots use the shared `fhp-evaluation-suite` API. A pinned
snapshot of that evaluator is bundled for reproducible cloud runs; its
provenance and minimal SD-CFR extensions are in `fhp_evaluation/VENDORED_FROM.md`.
The conventional snapshot adapter is
`deep_cfr_poker.evaluation_adapter`. Install it from this directory with
`python -m pip install -e ../../fhp-evaluation-suite`; then run
`fhp-evaluate benchmark SNAPSHOT --deals 10000 --seed 2026` or
`fhp-evaluate lbr SNAPSHOT --deals 1000 --seed 2026`.

The benchmark uses both-seat duplicate deals and corrected LooseAggressive
bands `(-300,-100)`. LBR is reported as a lower bound, not exact exploitability.

## SD-CFR implementation

The selected **uniform-weighted SD-CFR** implementation from Leduc Experiments
28/29 is now available as `deep_cfr_poker.SingleDeepCFRSolver`. It retains the
historical advantage networks instead of fitting an average-policy network.
The FHP game and existing compact replay/traversal optimisations are retained.

See [SD-CFR usage, provenance and evaluation restrictions](docs/SD_CFR.md).
Opt-in traversal parallelism is available through
`ParallelSingleDeepCFRSolver` (raw inputs) and
`ParallelStructuredSingleDeepCFRSolver` (Experiment 3/4 structured inputs).
Both use Ray workers and one central learner, without fitting an average-policy
network. See the [parallel solver instructions](docs/SD_CFR.md#parallel-traversal-solver).
Experiments 2--4 use sequential solvers; Experiments 5--6 use parallel traversal.
Experiment 7 additionally tests synchronous distributed fitting; it is opt-in,
with numerical and timing preflight checks, not a replacement for Experiment 5.
The former conventional Deep CFR Experiment 1 is archived; the active
Experiment 1 is now the SD-CFR efficiency audit below, not a long-horizon
training run. SD-CFR archives are not conventional policy snapshots
and must not be passed to the average-policy evaluation commands above.

## Experiment 1: SD-CFR efficiency audit

A short three-seed, three-repeat fixed-work benchmark compares the reference
SD-CFR implementation with live scripted inference and with scripted inference
plus lossless binary replay compression. It checks networks, replay, optimiser,
RNG states and playable policy outputs before interpreting speed measurements.
Production solver defaults are unchanged. See the
[experiment specification and local/GCP commands](experiments/fhp/exp1_sd_cfr_efficiency/README.md).

## Experiment 2: optimised SD-CFR, 24 hours

Three seeds (`0, 1, 2`) train concurrently on separate `n2-standard-8` VMs for
24 active hours each, retaining playable policies at 6, 12, 18 and 24 hours.
The selected uniform algorithm is unchanged: scripted live inference and
losslessly packed replay improve implementation efficiency. Historical
networks are stored once in bounded-memory chunks; no full replay dumps are
retained. The output is the historical mixture, never the final network alone.

The cloud workflow runs equivalence, capacity and evaluator smoke checks,
then training, aggregation, an evaluation-cost profile, and standalone rule-agent,
LBR and temporal head-to-head evaluation. No UCV checkpoints, previous evaluation
outputs or cross-bucket access are required; cross-algorithm comparisons are deferred.
LBR uses the exact own-reach mixture
at queried histories, without enumerating the game tree. A failed cost gate
preserves all training outputs and stops before full evaluation.

See [Experiment 2 configuration and launch instructions](experiments/fhp/exp2_sd_cfr_24h/README.md).

## Experiment 3: suit-canonical structured inputs, 24 hours

Experiment 3 retains Experiment 2's three seeds, 24-hour budgets, hardware,
8 x 32 residual networks and standalone evaluation. Only the input representation
changes to the exact 183-value **player-observable** encoder from FHP UCV-ESCHER
Experiment 2. This includes lossless suit canonicalisation and derived poker
features, but not the UCV network architecture, critic input, or later features.
Compact two-bit replay preserves every float32 input exactly; historical-policy
evaluation uses the versioned encoder too. No other experiment outputs are required.

See [Experiment 3 specification and launch instructions](experiments/fhp/exp3_sd_cfr_structured_24h/README.md).

## Experiment 4: Experiment 3 on n2-standard-16

The same structured-input learner runs for 24 active hours on three separate
**n2-standard-16 (16 vCPU, 64 GiB)** VMs. Training seeds, networks, encoder,
optimisation, replay, checkpoints and standalone evaluation are unchanged.
Traversal remains sequential with one Torch thread; this tests hardware size,
not parallel SD-CFR, so a substantial speed-up is not assumed. The smoke uses
the larger VM; other auxiliary stages retain their baseline resources.
Results have a dedicated experiment/report identity. No cloud comparisons or
full resumable training states are added.

See [Experiment 4 specification and launch instructions](experiments/fhp/exp4_sd_cfr_structured_n2_standard16/README.md).

## Experiment 5: Experiment 4 with eight traversal workers

The same three seeds train for 24 active hours on the same three
`n2-standard-16` VMs, with eight Ray traversal actors within each VM.
The total traversal budget remains 320 per player per iteration (40 per actor);
network training, structured inputs, replay, policy checkpoints and evaluation
are unchanged. Cloud smoke checks real eight-actor correctness and checkpoint
compatibility before starting the long runs. Use the same code revision for the
sequential and parallel arms; their random streams differ, so identical
trajectories are not expected. No cloud run is launched automatically.

See [Experiment 5 specification and launch instructions](experiments/fhp/exp5_sd_cfr_parallel_24h/README.md).

## Experiment 6: 48 hours with resumable final state

Experiment 5's learner, three seeds, eight workers and `n2-standard-16` VMs
are unchanged. The active budget is extended to 48 hours, with playable policy
checkpoints every six hours and the same standalone evaluation protocol.
One final resumable state per seed additionally preserves packed replay, Adam,
random streams and counters alongside the full historical strategy archive;
no intermediate replay dumps are retained. Explicit continuation uses a new run
ID and preserves the original outputs.

See [Experiment 6 configuration, retention and continuation instructions](experiments/fhp/exp6_sd_cfr_parallel_48h/README.md).

## Experiment 7: eight-worker distributed fitting

Experiment 5's 24-hour configuration is unchanged except that its eight actors
now also perform synchronous advantage-network fitting. Global batch size,
normalization, replay sampling, Adam state and output-policy weighting are
preserved. Strict real-worker gradient/Adam checks gate long cloud training.
Accumulated full-fit drift is explicitly reported, not reclassified as equivalence.
The approved 24-hour follow-up uses three seeds on separate n2-standard-16 VMs,
compares saved Experiment 5 policies head-to-head at 6/12/18/24 hours, and retains
rule-agent/temporal evaluation without routine LBR. No baseline retraining is needed.

See [Experiment 7 configuration and validation gates](experiments/fhp/exp7_sd_cfr_distributed_fitting_24h/README.md).

The [completed short fitting/throughput screen](experiments/fhp/exp7_sd_cfr_distributed_fitting_24h/SHORT_TEST.md)
provided modest early-loop speed gains, not evidence of long-horizon quality.
It remains available as a standalone one-VM engineering test with no automatic
long-run submission.

Fresh experiment repository for applying Deep Counterfactual Regret
Minimisation (Deep CFR) to flop hold'em poker (FHP).

## Canonical game contract

The repository uses OpenSpiel's `universal_poker` implementation with this
exact two-player, two-round limit configuration:

| Parameter | Value |
| --- | --- |
| `blind` | `50 100` |
| `raiseSize` | `100 100` |
| `firstPlayer` | `1 2` |
| `maxRaises` | `3 3` |
| `numRounds` | `2` |
| `numSuits` | `4` |
| `numRanks` | `13` |
| `numHoleCards` | `2` |
| `numBoardCards` | `0 3` |
| `numPlayers` | `2` |

This contract is pinned in `deep_cfr_poker/game.py` and matches the existing
FHP repository in this workspace, including its VR-Deep provenance commit.

## Experiment 13: selected Leduc Deep CFR configuration, 72 hours

[Experiment 13](experiments/fhp/deep_cfr_selected_72h/README.md) transfers the
completed Leduc Experiment 33 learning configuration directly to FHP. Initially,
seed 1234 trains for 72 solver hours, including scheduled policy fits, on the
same `n2-highmem-8` VM size used for FHP Experiments 10/12. It retains the
eight-layer width-32 advantage networks and two-layer width-32 policy network,
and exports evaluated policies plus full recovery checkpoints. Four additional
seeds are deferred until the initial result has been reviewed.

## Experiment 14: SD-CFR Experiment 6 components in Deep CFR

[Experiment 14](experiments/fhp/deep_cfr_sd6_72h/README.md) uses SD-CFR
Experiment 6's original 183-feature inputs, advantage-learning configuration,
lossless replay packing and eight traversal actors. Deep CFR retains its
selected `2x32` average-policy learner. Seed 1234 runs for 72 solver hours on
one `n2-standard-16` VM in `us-central1`, saving outputs to `europe-west1`.
Richer features and four additional seeds are deferred to future runs.

## Archived conventional Deep CFR experiment

The superseded experiment is retained under
`archive_exp1_deep_cfr_best_config_transfer` for historical reference only.
It transfers the previously selected Deep CFR configuration to
FHP over five fixed seeds. It uses 1,050 iterations, 320 traversals per player,
the `2x32` policy network, the residual LayerNorm centred-advantage `8x32`
network, and the approved optimiser, replay, and policy-fitting settings.

The implementation, smoke command, full command, output contract, and Google
Cloud Batch command are documented in
`experiments/fhp/archive_exp1_deep_cfr_best_config_transfer/README.md`.
Its historical cloud workflow is retained in
`docs/archive_GCP_DEEP_CFR_EXPERIMENT1.md`; it is not the active Experiment 1.

For complete project setup, IAM, smoke testing, monitoring, logs, output
retrieval, resource sizing, and cleanup instructions, see
`docs/GCP_BATCH_EXPERIMENTS.md`.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
pytest
```

Exact full-tree exploitability and policy enumeration are disabled for normal
FHP training because the game tree is too large. Experiment checkpoints should
be saved for sampled head-to-head evaluation.

## Experiment 8: rich AE matched-input confirmation

Three fresh 48-active-hour SD-CFR runs (seeds 0/1/2), using the exact
UCV Experiment 38 AE features and the selected Experiment 6 learning recipe.
UCV is reused as a historical reference. See the [experiment contract and launch
instructions](experiments/fhp/exp8_sd_cfr_rich_ae_48h/README.md).

## Paper-configured conventional Deep CFR reference

[Experiment 10](experiments/fhp/deep_cfr_paper_fhp_72h/README.md) runs the
published FHP recipe for 72 active hours, matching Leduc Experiment 31,
with resumable training state and checkpoint comparisons. It is separate
from the SD-CFR experiments and records the remaining replication assumptions.
