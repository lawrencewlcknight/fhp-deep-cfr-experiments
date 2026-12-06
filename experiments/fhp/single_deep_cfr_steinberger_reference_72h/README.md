# Experiment 11: author-reference SD-CFR on thesis FHP

This experiment transfers Steinberger's released FHP SD-CFR learning recipe to
this repository's three-card-flop game. Five independent seeds — **1234, 2025,
31415, 27182 and 16180** — each receive **72 cumulative active training hours**.
The complete historical strategy is retained with linear iteration weights.
There is no fitted average-policy network.

The game is deliberately the thesis game so saved policies can play existing
Deep CFR, SD-CFR, VR-Deep and UCV policies. Steinberger's released script instead
uses `Flop5Holdem`, which deals five public cards at the flop. This is an
**author-configuration transfer to thesis FHP**, not a reproduction of the
published game's numerical curve. The 72-hour stopping rule is also this study's
choice: the released FHP head-to-head script requests 150 outer iterations
(300 alternating player updates). Production here has no iteration cap.

## Source and frozen learning specification

The implementation follows these pinned MIT-licensed releases, with attribution
and licenses retained in the repository's third-party notices:

- [Deep-CFR at 2e664eb](https://github.com/EricSteinberger/Deep-CFR/tree/2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5),
  especially [paper_experiment_sdcfr_vs_deepcfr_h2h.py](https://github.com/EricSteinberger/Deep-CFR/blob/2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5/paper_experiment_sdcfr_vs_deepcfr_h2h.py).
- [PokerRL at e02ea66](https://github.com/EricSteinberger/PokerRL/tree/e02ea667061b96912e424231da071b6f20a262f7).

| Component | Retained setting |
| --- | --- |
| Logical learner actors | 20 independent replay shards per player |
| External sampling | 15,000 traversals per shard, player and outer iteration: 300,000 per player |
| Player order | Player 0 traversal/fit, then player 1 traversal/fit |
| Advantage fitting | 4,000 updates per player, using 512 samples per shard with at least 512 records |
| Full-shard minibatch | 20 × 512 = 10,240 samples per update when all shards are populated |
| Network | Author feedforward card prelayers, 192 card units; merge/table and final widths 64; dueling value/advantage output |
| Initialisation | Fresh advantage network and fresh Adam at each player fit |
| Optimisation | Adam learning rate 0.001, no decay; author gradient clipping convention, norm 10 |
| Replay | 2 million records per shard per player: 40 million per player in total |
| Targets/loss | Author external-sampling target and linear iteration-weighted regression conventions |
| Historical policy | All archived strategy networks, linear iteration weights; one sampled network per player for the entire hand |
| Strategy replay/network | Disabled; not needed for the SD-CFR output |

Twenty *logical* shards preserve the author's traversal, minibatch, replay and
per-shard fitting semantics. They are executed sequentially in the initial
portable implementation; physical execution is not twenty concurrent VMs or
workers. Torch fitting uses eight CPU threads. This differs from the release's
24-core distributed execution, so active-hour throughput is implementation and
hardware dependent. Shards must not be collapsed into a pooled reservoir or
have traversal/minibatch budgets divided by twenty.

The native game adapter uses observable private/public cards and betting state,
without the thesis's rich hand-strength features. `deep_cfr_poker/game.py` fixes
this exact OpenSpiel contract:

```text
universal_poker(betting=limit, numPlayers=2, numRounds=2,
  numSuits=4, numRanks=13, numHoleCards=2, numBoardCards="0 3",
  blind="50 100", raiseSize="100 100", maxRaises="3 3", firstPlayer="1 2")
```

There is no turn or river. Raises are 100 chips in both rounds; the small blind
acts first preflop and the other player first after the flop. One big blind is
100 chips. The author's game also uses pot-sized raises, different raise caps
and an opening small-blind call restriction; those rules are replaced by the
thesis rules above.

The adapted observation has 151 inputs: private cards, three public-card slots
and public betting state/history. Card sets are sorted to respect OpenSpiel's
information sets. Absolute suit identities are retained, with no engineered
hand-strength features. The source's feature accounting uses a virtual
20,000-chip starting stack and a 4,000-chip reward divisor; these are encoding
and learning scales, not changes to the thesis game's payoffs or rules. The
resulting network has 109,188 parameters. Input mapping and numerical fidelity metadata are saved with every
run; source hashes cover the runner, configuration, learner, storage, feature
adapter, core network, game and evaluation code.

## Budgets, clocks and storage

The active clock includes traversals, regret fitting and archive capture. It
excludes policy-manifest persistence, duplicate-deal evaluation, full-checkpoint
persistence, installation and uploads. Those costs are recorded separately.
Full-history archive storage and inference costs are part of the deployment
comparison even though there is no average-policy fit.

Training always stops at a complete outer iteration, after both player updates.
An iteration can be long: 72 hours, the half-hour recording schedule and the
two-hour recovery cadence are thresholds, not mid-iteration interrupt points.
Actual time, nodes and iteration coordinates are retained. Several thresholds
crossed by one iteration identify the same policy, not independent observations.

- Policy-prefix manifests: first completed iteration, each 30-minute active
  threshold, 0.1/0.25/0.5/1/2/5/10/15 million node visits, and the final boundary.
- Full recovery: initially, first completed boundary at least two active hours
  after the previous full save, and the final boundary. `checkpoints/latest.pt`
  is replaced atomically. Immutable endpoint aliases are retained.
- Archive: one shared directory of immutable float32 network chunks. Small policy
  manifests reference a checksummed historical prefix; the full history is not
  copied for every half-hour checkpoint.
- Recovery state: networks, every replay shard and stream counter, algorithm and
  RNG state, archive prefix, clocks and recording schedule. **The shared archive
  directory is required alongside `latest.pt`**; cloud resume restores both.
- Continuation: `--training-hours` is the cumulative target. An interrupted run
  resumes to 72; an explicitly extended run can continue to a later target.
  Seed, configuration, source hashes, Python and numerical-package versions
  must match. Smoke checkpoints cannot resume as production.

`analysis/training_summary.json` records peak RSS, archive/checkpoint bytes,
full-save timings, evaluation time and measured session wall time. Hard-linked
endpoint aliases are counted once in storage totals. Its wall-clock scope is
explicit: the current session is measured through the final full checkpoint,
excluding the final report upload. The durable cumulative ledger is saved before
each full checkpoint. After a restart it therefore excludes that previous
checkpoint write and any work after the saved boundary; it does not reconstruct
unrecorded failed-session time.
There is no reliable 72-hour iteration-count or wall-time estimate until a full
production iteration has been measured.

## Evaluation and compatible comparisons

Every recorded policy uses the same inexpensive monitor as Deep CFR Experiment
10: **1,000 duplicate deal pairs per opponent**, against the five established
rule agents plus uniform legal play and always-check/call. The loose-aggressive
agent retains the documented local threshold correction. A deal is replayed
with seats exchanged, so each opponent receives 2,000 hands.

At the first completed boundary crossing **24, 48 or 72 active hours**, a
separate **10,000-pair evaluation against the five rule agents** is recorded.
Diagnostics remain at the ordinary 1,000-pair budget. If a single outer
iteration crosses multiple endpoints, the common saved policy is evaluated once
and linked to each crossed threshold.

Base evaluation seed is 928371; opponent streams use stride 1,000,003. Rule
streams retain their monitor offsets when diagnostics are omitted. These streams
are independent of training. The trajectory policy samples a linearly weighted
archive member once per player at each hand's start and retains it throughout
that hand. It does not average network outputs or resample a member at every
action. The stored history is never subsampled for these evaluations.

Results are winnings in **mbb/hand**, not whole-game exploitability. Per-policy
Student-t 95% intervals use independent duplicate-pair means; they measure
finite-deal uncertainty. Checkpoints share training and evaluation streams.
Across-run summaries must use training seeds as units, and direct-play matrices
must not treat shared-policy cells as independent training replications.

Saved policies permit a later, separately specified head-to-head analysis with
50,000 duplicate pairs per cell. Use 24h/48h checkpoints for matched comparisons
with historical cohorts; 72h versus an older 48h endpoint has different budgets.
Existing conventional Deep CFR Experiment 10 launched **one** seed, 1234; its
configuration's five-seed list does not mean five runs already exist. The five
new SD-CFR runs therefore do not establish a balanced five-versus-five comparison
without additional Deep CFR training. No additional Deep CFR work is launched
by this experiment.

## Local smoke, full-recipe pilot and continuation

Run from the repository root:

```bash
python -m experiments.fhp.single_deep_cfr_steinberger_reference_72h.run train \
  --output-dir outputs/exp11_smoke_seed_1234 --seed 1234 --smoke

python -m experiments.fhp.single_deep_cfr_steinberger_reference_72h.run train \
  --output-dir outputs/exp11_full_recipe_pilot_seed_1234 --seed 1234 \
  --full-recipe-pilot --device cpu --torch-num-threads 8

python -m experiments.fhp.single_deep_cfr_steinberger_reference_72h.run train \
  --output-dir outputs/exp11_seed_1234 --seed 1234 --training-hours 72 \
  --device cpu --torch-num-threads 8

python -m experiments.fhp.single_deep_cfr_steinberger_reference_72h.run train \
  --output-dir outputs/exp11_seed_1234 --seed 1234 --training-hours 72 \
  --device cpu --torch-num-threads 8 --resume
```

Smoke keeps the 192/64 network and all twenty shards, but reduces traversal,
fitting and replay work. It uses two pairs against diagnostic opponents only.
It verifies integration, not production throughput or memory requirements.

The full-recipe pilot runs **one complete production outer iteration**, with
unreduced networks, twenty 15,000-traversal shards per player, 4,000 updates and
512 samples per shard. Its status is `iteration_limit_reached`, not completion
of the 72-hour study. Use a separate output prefix. Review iteration duration,
peak RSS, checkpoint size/save time, archive growth and monitor cost before
committing all five VMs to the long run. Initial replay occupancy does not by
itself establish eventual full-buffer memory usage.

`--max-iterations N` provides another explicit cumulative pilot limit. Production
has no such limit. To extend a completed production run, use `--resume` with the
same source/environment and a larger cumulative `--training-hours` target.

## Cloud specification and recovery

`gcp/single_deep_cfr_steinberger_fhp_72h_batch.py` **writes JSON only**. It never
submits a job. Production defaults to all five seeds, one isolated standard
`n2-highmem-8` per seed, parallelism five. Each VM has eight vCPUs, 64 GB RAM
(60,000 MiB requested), a 200 GB balanced boot disk and eight Torch threads.
The standard production wall-time ceiling is 168 hours; this is a limit, not a
runtime prediction. Automatic retries are disabled.

Smoke and full-recipe pilot modes default to **seed 1234 only**, with two-hour
and 24-hour wall ceilings respectively. Explicit `--seeds` and `--parallelism`
can override task selection. Increasing wall time cannot change the active
training target. A failed or timed-out task leaves its last complete recovery
state for an explicit resume.

Choose exactly one pinned source: a full pushed 40-character Git SHA, or a GCS
source archive together with its complete SHA256. The archive must contain the
repository files directly at its root. The wrapper verifies its digest and
rejects links and paths escaping extraction. Source identity and resolved
package versions are retained.

```bash
python gcp/single_deep_cfr_steinberger_fhp_72h_batch.py \
  --kind smoke --repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA \
  --run-id fhp-exp11-smoke-UNIQUE --output /tmp/fhp_exp11_smoke.json

python gcp/single_deep_cfr_steinberger_fhp_72h_batch.py \
  --full-recipe-pilot --repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA \
  --run-id fhp-exp11-pilot-UNIQUE --output /tmp/fhp_exp11_pilot.json

python gcp/single_deep_cfr_steinberger_fhp_72h_batch.py \
  --repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA \
  --run-id fhp-exp11-72h-UNIQUE --output /tmp/fhp_exp11_train.json
```

For archive sourcing, replace `--repo-ref ...` with
`--source-archive-uri gs://BUCKET/source.tar.gz --source-archive-sha256 FULL_SHA256`.
The destination defaults to the existing FHP results bucket, with one
`<run-id>/seed_<seed>/` prefix per task. A fresh run atomically claims that prefix
to prevent accidental overwrites. Stable checkpoint uploads are synchronous and
exclude temporary files. Archive dependencies upload before recovery pointers,
including in the exit trap; training/upload failures return a nonzero task exit.

For recovery, regenerate JSON with the same run ID, seed selection, source and
bucket, adding `--resume`; submit under a new Batch job name. The wrapper restores
the complete run directory, validates source identity, and installs the saved
package versions before training. Resume only interrupted seeds using `--seeds`.
A cloud source or environment mismatch fails rather than silently changing the
learner. The JSON builders above do not launch VMs.

## Validation

Run the solver, adapter, evaluation and experiment tests before the smoke and
full-recipe pilot. The experiment tests cover safe-boundary completion, rolling
recovery, source/configuration rejection, separate endpoint budgets and pinned
cloud specifications:

```bash
python -m pytest tests/test_steinberger_fhp_*.py
```

Archive checksums, rule policies, game parameters and output units must also be
validated through the shared evaluator before combining these runs with older
policies. Tests and a reduced smoke are necessary checks; production readiness
also requires measured full-recipe resource behavior.

Native fidelity tests additionally accept `STEINBERGER_POKERRL_ROOT`, pointing
to the pinned PokerRL checkout, with its `gym` and `pycrayon` dependencies
available. They compare initialization, network outputs, regression loss and
every parameter gradient against the original network, and compare observation
vectors and legal masks across all 64 thesis betting histories and three card
deals. The latter uses the original observation/history functions with the
thesis game rules; it does not claim the original five-card game is identical.

Local validation on 6 December 2026 passed 115 tests covering the new modules
and existing FHP game, evaluation and Deep CFR experiment interfaces. A reduced
end-to-end training run completed. A full 2-million-record replay shard saved
and reloaded exactly (48 MB of occupied arrays), and a production-sized
20-by-512 minibatch update ran successfully. The full 40-shard replay arrays
therefore require 1.92 GB, before framework, fitting and checkpoint overhead.
These checks do not replace the full-recipe VM timing pilot described above.
