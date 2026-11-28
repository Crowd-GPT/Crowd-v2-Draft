"""Crowd-v2 shared protocol package (no torch)."""
from .protocol import (  # noqa: F401
    SCHEMA,
    ProtocolError,
    RoundManifest,
    ShardClaim,
    ShardResult,
    Submission,
    canonical_json,
    digest_of,
)
from .tracks import (  # noqa: F401
    MODE_TRACK,
    TRACK_MODES,
    Mode,
    Track,
    TrackError,
    is_full_rank,
    track_for_mode,
    validate_mode_track,
)
from .determinism import (  # noqa: F401
    DeterminismError,
    apply_delta,
    apply_sparse_delta,
    bf16_bits_to_float,
    ema,
    float_to_bf16_bits,
    hash_bits,
    quantize,
    weighted_mean,
)
from .master_state import MasterState  # noqa: F401
from .crosscheck import CrossCheckError, majority_hash, majority_verdict, three_way  # noqa: F401
from .duel import (  # noqa: F401
    DuelError,
    DuelPending,
    DuelVerdict,
    judge_duel,
    requires_duel,
    validate_arbiter,
)
from .duel_registry import DuelCase, DuelRegistry, DuelState  # noqa: F401
from .shard_manifest import (  # noqa: F401
    ManifestError,
    ShardCommitment,
    ShardManifest,
    build_manifest,
    manifest_from_hashes,
    verify_shard,
)
from .shard_aggregator import (  # noqa: F401
    DeltaProposal,
    MergeReport,
    ShardAggregator,
    ShardError,
    ShardSpec,
    ShardedAggregator,
)
from .coordinator import Coordinator  # noqa: F401
from .coordinator_state import CoordinatorState  # noqa: F401
from .state_store import SQLiteStore, StoreError as StateStoreError  # noqa: F401
from .gate import GateVerdict, judge_delta  # noqa: F401
from .gate_attestation import (  # noqa: F401
    AttestationError,
    attestation_root,
    build_attestation,
    derive_gate_state,
    verify_attestation,
)
from .aggregator_worker import AggregatorError, ShardWorker  # noqa: F401
from .hf_store import (  # noqa: F401
    DEFAULT_REPO_ID,
    HFObjectStore,
    MemoryObjectStore,
    ObjectStore,
    StoreError as HFStoreError,
    adapter_key,
    checkpoint_key,
    delta_key,
    duel_key,
    manifest_key,
    round_prefix,
    shard_result_key,
)
from .governor import (  # noqa: F401
    AmdProbe,
    CompositeProbe,
    CpuProbe,
    ForeignProcess,
    Governor,
    GovernorError,
    NvidiaProbe,
    NullProbe,
    Probe,
    Sample,
)
from .platform_gpu import (  # noqa: F401
    MacGpuProbe,
    WindowsGpuProbe,
    host_probe,
    platform_probe,
)
