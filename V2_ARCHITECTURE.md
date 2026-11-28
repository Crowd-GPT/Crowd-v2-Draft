# CrowdGPT v2 architecture

Status: draft for review, 2026-11-28.

## What the current tree already gives us

- `CrowdGPT-Server/orchestrator/` is already the control plane: SQLite state,
  signed node records with `roles` and `bond_rounds`, round records with
  `leader`/`witnesses`, Merkle roots, submission bookkeeping, and Ed25519
  identities. It does not import torch.
- `CrowdGPT-Server/server.py` is the monolith: 6.2k lines, torch, a fp32
  `global_weights` vector (2.6 GB for the current model), delta decoding,
  aggregation, checkpoint writes, and HTTP.
- `CrowdGPT/client.py` already has the 4 GB ladder: head to CPU, fewer resident
  blocks, streamed blocks, smaller loss chunks, CPU-only fallback. It also has
  the paradigm switch, the sparse delta codec, and ReLoRA adapter folding.
- `CrowdGPT-Server/solo_check.py` already has the paired-window margin and the
  measured bf16 shipping band.
- `CrowdGPT/client.py:2581` already guards the CPU-head embedding path so a
  pre-degraded peer does not look like a cross-check outlier.
- The client repo already has v2 experiments for bf16 margins, paradigm smoke
  tests, staleness, codecs, and rank probes.

## Two findings that change the plan

### 1. The false-flag fix exists, but the gate is not wired

`server.py:4140 set_replay_evaluator(...)` is the entry point for the paired
rule and `bf16_band`. A grep of the whole server tree finds no caller. With no
evaluator registered, `objective_gate_state()` reports `unmeasured`, and
`_objective_cross_check_cohort` accepts every delta without measuring it. That
is safer than the old geometry gate, but it also means v1 false flags are not
currently being caught by the objective rule in production. The v2 aggregator
must own this gate and publish signed verdicts.

The CPU-head dtype guard is present, but there is no regression test that runs
the same delta through a GPU-head and a CPU-head path and checks the verdict.
Add one, plus telemetry for `head_on_gpu` and `headDtype` in the submission.

### 2. ReLoRA deltas are already wire-compatible with the flat base vector

`client.py:_sparse_base_block` folds `mod.delta_weight()` into the base-weight
slot before upload, and skips the `A`/`B` factors. The server sees a normal flat
delta. That removes the hardest layout problem. The remaining problem is
semantic: a ReLoRA delta is a low-rank proposal against a frozen base and must
not be averaged as if it were a full-rank backprop delta without a policy.

## Proposed v2 split

### Coordinator, no torch

A new `coordinator/` service that imports `orchestrator` and SQLite only. It
stores manifests, not weights or delta bytes. Endpoints:

- `POST /v2/nodes/register` with role claims (`trainer`, `aggregator`, `witness`).
- `GET /v2/rounds/current` returns the manifest: base revision and hash, codec,
  tracks, allowed modes, ordered delta hashes, weights, aggregator shard
  assignments, witness count, deadline, eval-set hash.
- `POST /v2/submissions` registers a delta hash, mode, track, module scope,
  tokens, steps, dtype, and device. Bytes go to the Crowd-v1.5 HF repo; the
  coordinator stores only the revision and hash.
- `POST /v2/aggregator/claim` and `POST /v2/aggregator/result` carry signed
  shard claims and signed shard results.
- `GET /v2/checkpoints/latest` returns a signed HF revision pointer, not the
  checkpoint.

The coordinator's budget is a 1 GB VPS: SQLite, JSON, signatures, and Hugging
Face revision pointers. Model math never runs there.

### Storage, Hugging Face only

The blob store is the existing model repo, `Vxtzq/Crowd-v1.5`. No R2, no S3.
`v2/hf_store.py` implements `HFObjectStore` and the path scheme:

- `v2/rounds/{round:06d}/deltas/{delta_hash}.spk`
- `v2/rounds/{round:06d}/manifest.json`
- `v2/rounds/{round:06d}/duels/{duel_id}.json`
- `v2/checkpoints/step-{step:08d}/{filename}`
- `v2/adapters/{segment}/{filename}`

Every manifest names an HF commit SHA. Clients fetch from
`https://huggingface.co/Vxtzq/Crowd-v1.5/resolve/{sha}/{path}`, so a later
upload cannot change what a round was built from. Untrusted clients do not need
HF write tokens: they submit small sparse deltas to the coordinator or an
aggregator, which batches them into one `create_commit` per round. Trusted nodes
may upload directly with a write token; the coordinator records the OID either
way.

The repo is a model repo, so old delta files should be short-lived and deleted
after a checkpoint absorbs them. Git history keeps the blobs, so if repo size
becomes a problem, the fallback is a separate HF dataset repo for ephemeral
deltas, not a return to S3.

### Aggregator, sharded running mean

A trusted PC claims a parameter shard, not necessarily the whole model. It
downloads only the delta slices for its shard, maintains the base slice and an
EMA of the round means, and publishes a signed shard manifest. A second and
third witness recompute the same shard and must match. The coordinator accepts a
shard only with k-of-n matching hashes.

This is the "running mean" idea, made concrete:

- per round: `m_t = mean_i(delta_i)` over the shard, weighted by tokens;
- running state: `s_t = beta * s_{t-1} + (1 - beta) * m_t`;
- the published shard update is `s_t`, or `base_slice + lr * s_t`.

The current server's outer momentum is the single-shard version of this. Shard
it, and a 4 GB PC can aggregate a 1B model at 1/S memory. The shard boundaries
are fixed and content-addressed, so a replacement aggregator can resume from the
last signed shard state.

### Tracks, not one mixed pool

- **Base track:** full backprop (Tier A) and full-parameter local training
  (Tier B). Deltas cover the flat base vector. Aggregate with token-weighted
  means plus outer momentum.
- **Adapter track:** ReLoRA (Tier C). Deltas are low-rank proposals against a
  frozen base. Keep them in a separate track and merge them into the base only
  at segment boundaries, or into a shared adapter that is applied on top of the
  base. Never average them directly with full-rank deltas.

Cross-checks then have a clear meaning: base-track deltas are judged on the
base loss; adapter-track deltas are judged after expansion on the same paired
windows. Mode-specific margins are calibrated per track.

## Client tiers

| Tier | Hardware | Method | Approx. VRAM |
|---|---|---|---|
| A | full PC | full-rank backprop, SparseLoCo upload, may aggregate | 8 to 16 GB |
| B | light PC | full-parameter local (K=4 to 8), SparseLoCo | 1.3 to 3 GB at 200M to 500M |
| C | phone/browser | local + ReLoRA (rank 64 to 128), adapter deltas | 0.7 to 1.2 GB at 200M |

The existing VRAM ladder is the Tier B/C enabler. The missing client piece is a
single `local_relora` paradigm: per-module local losses, adapters on the linear
layers, a trainable low-rank readout adapter, and a segment merge schedule.

## Numerics contract

- Ship deltas as bf16 (or a 2-bit SparseLoCo codec). Measure the bf16 band on the
  same paired windows and pass it to `judge_paired`.
- Canonicalize aggregation: fixed shard boundaries, sorted delta hashes, CPU
  float64 or integer accumulation, and a hash over tensor bytes. GPU float32
  sums are not a cross-check contract.
- Record `head_on_gpu`, `headDtype`, `computeDtype`, and `codec` per submission.
  A CPU-head peer is allowed, but its eval must use the same dtype path as the
  replay.
- Add a CPU-head vs GPU-head regression test: same base, same delta, same
  windows, verdict must agree within the bf16 band.

## P2 implementation (2026-11-28)

- `v2/duel_registry.py`: `PENDING`, `ASSIGNED`, `RESOLVED`, `UNRESOLVED` states;
  deterministic `assign_auto` that excludes both authors and requires trust
  score 1; `blocked_delta_hashes` for unresolved cases; `loser_delta_hashes` for
  resolved ones.
- `v2/shard_aggregator.py`: contiguous shard specs, deterministic bf16 running
  mean, first observed round initializes the mean (so it is not silently scaled
  by `1 - beta`), and duel-aware filtering. A pending or unassigned duel blocks
  both deltas from every shard. A resolved winner is merged; the loser is not.
- `v2/coordinator.py`: `submit`, `report_divergence`, `assign_arbiter`,
  `resolve`, `merge`, and a round status view. The merge path has no branch that
  picks a side by itself.
- Tests: 56 passing, including pending-blocked, no-arbiter-unresolved,
  only-winner-merged, both-harmful-dropped, wrong-arbiter-rejected, and
  deterministic shard hashes.

If no eligible third client exists, the case becomes `UNRESOLVED` and both
deltas stay blocked. The round can proceed with the other deltas; the blocked
pair is held for a later arbiter.

## P3 implementation (2026-11-28)

- `v2/state_store.py`: stdlib SQLite persistence for submissions, duels, shard
  results, manifests, and node trust. No weights and no delta bytes.
- `v2/coordinator_state.py`: the service state machine. It loads duel cases on
  startup, assigns only independent arbiters, stores verdicts, computes a 2-of-3
  shard-hash majority, and publishes a `RoundManifest` plus duel records to the
  object store.
- `v2/service.py`: FastAPI wrapper. Endpoints for submissions, duels, arbiter
  assignment, verdicts, shard results, round status, manifest publication, and
  node trust. It imports no torch.
- `v2/gate.py`: per-delta paired-margin verdict for the aggregator, including
  the measured bf16 band.
- `v2/hf_store.py`: revision-pinned Hugging Face storage on
  `Vxtzq/Crowd-v1.5`, plus an in-memory store for tests.
- Tests: 72 passing, including the full HTTP duel flow, SQLite reload, HF path
  and batch commit, shard majority, and paired gate.

Service defaults are `CROWDGPT_V2_DB=:memory:`,
`CROWDGPT_V2_STORE=memory`, and `CROWDGPT_V2_BASE_REVISION=main`. A production
deployment sets the SQLite path, `CROWDGPT_V2_STORE=hf`, and `HF_TOKEN`.

The coordinator still does not merge. It records signed shard results and
manifests; the aggregator worker owns the model and the gate. That is the next
piece.

## P4 implementation (2026-11-28)

- `v2/aggregator_worker.py`: `ShardWorker` owns one shard. It evaluates every
  delta through `judge_delta`, passes only gate-accepted deltas to
  `ShardAggregator`, and lets the aggregator drop unresolved-duel pairs and
  resolved losers. It publishes a signed shard record to HF under
  `v2/rounds/{round:06d}/shards/{shard_id}/{aggregator_id}.json`.
- The shard record includes `merged`, `rejected`, `blocked`, `losers`, the
  per-delta gate verdicts, the output hash, and the running-mean state hash.
- Tests: 77 passing, including gate-rejected, pending-duel-blocked,
  only-winner-merged, missing-gate, and deterministic-state cases.

## Phases

1. **P0 audit:** done.
2. **P1 protocol and coordinator core:** done.
3. **P2 duel gating and sharded running mean:** done.
4. **P3 coordinator service, SQLite, HF storage, per-delta gate:** done.
5. **P4 aggregator worker:** done.
6. **P5 codec:** SparseLoCo 2-bit values, chunked top-k, Rice-coded indices,
   beta 0.95 error feedback. Keep SPK1 as the fallback.
7. **P6 client:** `local_relora` paradigm, readout adapter, segment merge, 4 GB
   end-to-end run.
8. **P7 deployment:** coordinator on a 1 GB VPS, aggregators on trusted PCs,
   browser Tier C pilot.

## Decisions taken on 2026-11-28

1. **ReLoRA:** a shared adapter track. The base stays full-rank; ReLoRA deltas
   aggregate into a shared adapter and are merged into the base only at segment
   boundaries.
2. **Aggregator output:** an aggregated sparse delta each round, plus a full
   checkpoint every N rounds. Clients apply the delta locally, but only through
   the canonical merge below, and verify the resulting state hash. If the hash
   does not match the signed manifest, the client falls back to the checkpoint
   instead of merging.
3. **Gate:** enforce the paired margin. Each client delta is measured against
   the base. When two client deltas diverge, the aggregator does **not** pick
   the one that looks safer. An independent third client, not one of the two
   authors, evaluates both on the same base and the same paired windows and
   signs the verdict. Until that verdict exists, neither delta is merged. A
   harmful delta is never merged. Aggregator output hashes still get a separate
   2-of-3 witness check for the deterministic merge; that is not the same job as
   arbitrating client deltas.
4. **Coordinator:** default to a new no-torch service using `orchestrator/` and
   SQLite. `server.py` stays as the reference aggregator.

## Third-client delta duel

`v2/duel.py` implements the mandatory rule. `requires_duel` marks the pair when
the two deltas diverge: one accepted and one rejected, or both accepted but
separated by more than the paired difference margin. Both harmful is not a duel
because neither can be merged; both accepted and statistically tied is not a
duel because both can be kept.

The arbiter must exist, be independent of both authors, and have trust score 1.
If it is missing, `judge_duel` raises `DuelPending`; the caller must hold the
pair rather than choose a side. The signed verdict is one of:

- both harmful: winner is `none`;
- one harmful: the other wins, according to the third client;
- both accepted and one is clearly better: the better one wins;
- both accepted and statistically tied: keep both, or break the tie by mean if
  the round requires a single update.

The verdict is a signed `DuelVerdict` with both gains, both margins, the direct
difference margin, the eval-set hash, and the bf16 bands. It goes into the round
record. The aggregator only merges the winner. This is separate from the 2-of-3
aggregator hash check, which still exists to catch a faulty merge.

## Deterministic merge contract

The authoritative weight state is a sequence of **bf16 bit patterns**. It is
not a float tensor and it is not a GPU-native buffer. This is what makes "0%
divergence" meaningful:

- `v2/determinism.py` defines the reference:
  `out_bits = round_bf16(float64(base_bits) + float64(delta_bits))`.
  Float64 addition is IEEE-754 deterministic for a fixed order; the final
  rounding is a pure bit operation.
- Sparse deltas are applied in sorted `(index, value_bits)` order. Duplicate
  indices have a fixed order.
- A round mean is a token-weighted `math.fsum` in float64, then bf16. Weights
  are integer token counts.
- The running mean is `beta * previous + (1 - beta) * mean` in float64, then
  bf16.
- The state hash is SHA-256 over the little-endian bf16 bit pattern.
- `v2/crosscheck.py` implements 2-of-3 majority on shard hashes and verdicts.

Every aggregator publishes the shard output hash and the verdict root. Every
client applies the delta with the same function and checks the resulting hash
against the signed manifest. A mismatch is a hard failure: do not merge, fetch
the checkpoint. The same function is implementable in JavaScript with
`Number` (float64) and bit operations, so browser clients follow the same rule.

Training compute itself may be nondeterministic across GPUs. The delta is a
proposal; the merge and the state hash are the contract. That is the only place
where bit-exactness is required.
