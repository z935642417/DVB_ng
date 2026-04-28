"""Abstract base classes for DVB standard configurations and demodulators."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class BaseConfig(ABC):
    modulation: Any
    code_rate: Any
    symbol_rate: Optional[float] = None
    sample_rate: Optional[float] = None
    frequency: float = 0.0

    @abstractmethod
    def validate(self) -> None: ...

    @abstractmethod
    def is_valid_modcod(self) -> bool: ...

    @abstractmethod
    def get_bits_per_symbol(self) -> int: ...

    @abstractmethod
    def get_frame_length(self) -> int: ...


class BaseDemodulator(ABC):
    def __init__(self, config: BaseConfig):
        self.config = config

    @abstractmethod
    def process(self, signal, if_frequency: float = 0.0) -> Dict[str, Any]: ...

    @abstractmethod
    def get_status(self) -> Dict[str, Any]: ...

    @abstractmethod
    def reset(self) -> None: ...
