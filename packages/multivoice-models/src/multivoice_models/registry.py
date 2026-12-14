"""Name-to-factory registry for model components."""

from collections.abc import Callable

from multivoice_models.errors import RegistryError


class Registry[T]:
    """Register and resolve components by name.

    Factories are called on every ``get`` so callers receive fresh
    instances; registration never imports heavy dependencies.
    """

    def __init__(self) -> None:
        """Create an empty registry."""
        self._factories: dict[str, Callable[[], T]] = {}

    def register(self, name: str, factory: Callable[[], T]) -> None:
        """Register a component factory under a unique name.

        Args:
            name: Component name, e.g. ``multivoice-flow``.
            factory: Zero-argument callable producing the component.

        Raises:
            RegistryError: If the name is already registered.
        """
        if name in self._factories:
            raise RegistryError(f"component {name!r} is already registered")
        self._factories[name] = factory

    def get(self, name: str) -> T:
        """Create and return the component registered under a name.

        Args:
            name: Registered component name.

        Returns:
            A fresh component instance.

        Raises:
            RegistryError: If the name is not registered.
        """
        factory = self._factories.get(name)
        if factory is None:
            known = ", ".join(self.names()) or "(none)"
            raise RegistryError(f"unknown component {name!r}; registered: {known}")
        return factory()

    def names(self) -> list[str]:
        """Return registered names, sorted."""
        return sorted(self._factories)
