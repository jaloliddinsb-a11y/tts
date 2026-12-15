"""Exception types for multivoice-models."""


class ModelsError(Exception):
    """Base error for all multivoice-models failures."""


class RegistryError(ModelsError):
    """Raised on duplicate or unknown component names."""


class ConfigError(ModelsError):
    """Raised when a configuration value is invalid."""


class DataError(ModelsError):
    """Raised when training data is malformed or unsupported."""


class CheckpointError(ModelsError):
    """Raised when a checkpoint cannot be read, written, or resumed."""
