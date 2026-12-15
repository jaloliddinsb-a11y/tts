"""Runtime type validation for frozen config dataclasses.

Annotations such as ``Literal["cpu", "cuda"]`` or ``float`` are not
enforced by Python, so a TOML file can smuggle in strings, booleans, or
non-finite numbers that later fail with an unrelated ``TypeError`` or,
worse, pass every comparison (``nan``). ``validate_fields`` checks every
field of a dataclass against its annotation and raises ``ConfigError``.
"""

import dataclasses
import math
import types
import typing
from typing import Any, Literal, get_args, get_origin

from multivoice_models.errors import ConfigError

__all__ = ["validate_fields"]


def _describe(annotation: Any) -> str:
    """Return a short human-readable name for an annotation."""
    if get_origin(annotation) is Literal:
        return "one of " + ", ".join(repr(v) for v in get_args(annotation))
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


def _check(owner: str, name: str, value: Any, annotation: Any) -> Any:
    """Validate one value against an annotation and return its normalized form."""
    where = f"{owner}.{name}"
    origin = get_origin(annotation)
    if origin is Literal:
        if value not in get_args(annotation) or isinstance(value, bool):
            raise ConfigError(f"{where} must be {_describe(annotation)}, got {value!r}")
        return value
    if origin is types.UnionType or origin is typing.Union:
        options = get_args(annotation)
        if value is None and type(None) in options:
            return None
        inner = [o for o in options if o is not type(None)]
        return _check(owner, name, value, inner[0])
    if origin is tuple:
        item_types = get_args(annotation)
        if not isinstance(value, (tuple, list)) or len(value) != len(item_types):
            raise ConfigError(f"{where} must be a sequence of {len(item_types)} numbers")
        return tuple(
            _check(owner, f"{name}[{i}]", item, item_type)
            for i, (item, item_type) in enumerate(zip(value, item_types, strict=True))
        )
    if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
        if not isinstance(value, annotation):
            raise ConfigError(f"{where} must be a {annotation.__name__}, got {value!r}")
        return value
    if annotation is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be a boolean, got {value!r}")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be an integer, got {value!r}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} must be a number, got {value!r}")
        if not math.isfinite(value):
            raise ConfigError(f"{where} must be finite, got {value!r}")
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported annotation {_describe(annotation)}")


def validate_fields(instance: Any) -> None:
    """Check and normalize every field of a (frozen) config dataclass.

    Integers given for float fields become floats; lists given for tuple
    fields become tuples.

    Args:
        instance: A dataclass instance, typically called from ``__post_init__``.

    Raises:
        ConfigError: If any field violates its annotation or is non-finite.
    """
    owner = type(instance).__name__
    hints = typing.get_type_hints(type(instance))
    for field in dataclasses.fields(instance):
        value = getattr(instance, field.name)
        checked = _check(owner, field.name, value, hints[field.name])
        object.__setattr__(instance, field.name, checked)
