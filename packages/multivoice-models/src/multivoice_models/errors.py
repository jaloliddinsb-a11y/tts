"""Exception types for multivoice-models."""


class ModelsError(Exception):
    """Base error for all multivoice-models failures."""


class RegistryError(ModelsError):
    """Raised on duplicate or unknown component names."""


class ConfigError(ModelsError):
    """Raised when a configuration value is invalid."""
