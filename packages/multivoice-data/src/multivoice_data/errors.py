"""Exception types for multivoice-data."""


class DataError(Exception):
    """Base error for all multivoice-data failures."""


class ManifestError(DataError):
    """Raised when a manifest or rejection file is malformed."""


class ConfigError(DataError):
    """Raised when a pipeline config or transcripts file is invalid."""


class ShardError(DataError):
    """Raised when a shard is invalid or fails checksum verification."""


class OptionalDependencyError(DataError):
    """Raised when an optional extra (vad, align) is required but missing."""
