"""Speech data pipeline for MultiVoice: segment, filter, align, shard, datasheet."""

from multivoice_data.align import Aligner, CtcForcedAligner, Span, UniformAligner
from multivoice_data.datasheet import generate_datasheet
from multivoice_data.errors import (
    ConfigError,
    DataError,
    ManifestError,
    OptionalDependencyError,
    ShardError,
)
from multivoice_data.manifest import (
    QualityMetrics,
    Rejection,
    Utterance,
    assign_split,
    read_manifest,
    read_rejections,
    split_by_speaker,
    write_manifest,
    write_rejections,
)
from multivoice_data.quality import QualityPolicy, QualityResult, evaluate, prepare_audio
from multivoice_data.shard import (
    ShardIndex,
    ShardInfo,
    ShardSample,
    read_index,
    read_shard,
    reconcile_shards,
    verify_shards,
    write_shards,
)
from multivoice_data.vad import (
    EnergyVad,
    Interval,
    Segment,
    SileroVad,
    VadConfig,
    VoiceActivityDetector,
    segment,
)

__version__ = "0.0.1"

__all__ = [
    "Aligner",
    "ConfigError",
    "CtcForcedAligner",
    "DataError",
    "EnergyVad",
    "Interval",
    "ManifestError",
    "OptionalDependencyError",
    "QualityMetrics",
    "QualityPolicy",
    "QualityResult",
    "Rejection",
    "Segment",
    "ShardError",
    "ShardIndex",
    "ShardInfo",
    "ShardSample",
    "SileroVad",
    "Span",
    "UniformAligner",
    "Utterance",
    "VadConfig",
    "VoiceActivityDetector",
    "__version__",
    "assign_split",
    "evaluate",
    "generate_datasheet",
    "prepare_audio",
    "read_index",
    "read_manifest",
    "read_rejections",
    "read_shard",
    "reconcile_shards",
    "segment",
    "split_by_speaker",
    "verify_shards",
    "write_manifest",
    "write_rejections",
    "write_shards",
]
