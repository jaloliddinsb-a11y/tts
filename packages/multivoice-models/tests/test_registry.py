import pytest

from multivoice_models import Registry, RegistryError
from multivoice_models.base import AudioChunk


def test_register_and_get() -> None:
    registry: Registry[AudioChunk] = Registry()
    chunk = AudioChunk(seq=0, data=b"\x00\x00", sample_rate=24000)
    registry.register("test", lambda: chunk)
    assert registry.get("test") is chunk
    assert registry.names() == ["test"]


def test_get_calls_factory_each_time() -> None:
    registry: Registry[list[int]] = Registry()
    registry.register("counter", list)
    first = registry.get("counter")
    second = registry.get("counter")
    assert first == second == []
    assert first is not second


def test_duplicate_registration() -> None:
    registry: Registry[int] = Registry()
    registry.register("x", lambda: 1)
    with pytest.raises(RegistryError, match="already registered"):
        registry.register("x", lambda: 2)


def test_unknown_name() -> None:
    registry: Registry[int] = Registry()
    with pytest.raises(RegistryError, match="unknown component"):
        registry.get("missing")


def test_names_sorted() -> None:
    registry: Registry[int] = Registry()
    registry.register("b", lambda: 2)
    registry.register("a", lambda: 1)
    assert registry.names() == ["a", "b"]
