"""Standard registry for DVB standard configurations and demodulators."""
from typing import Dict, Tuple, Type, List

_registry: Dict[str, Tuple[Type, Type]] = {}


def register_standard(name: str, config_cls: Type, demod_cls: Type) -> None:
    _registry[name] = (config_cls, demod_cls)


def get_standard(name: str) -> Tuple[Type, Type]:
    if name not in _registry:
        raise KeyError(f"Standard '{name}' not registered. Available: {list(_registry.keys())}")
    return _registry[name]


def list_standards() -> List[str]:
    return list(_registry.keys())
