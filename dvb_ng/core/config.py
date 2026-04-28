"""Configuration management for DVB standards.

Compatible with Python 3.8+.
"""

from dataclasses import dataclass
from typing import Optional, Set, Dict

from dvb_ng.core.base import BaseConfig
from dvb_ng.core.types import (
    ModulationType,
    CodeRate,
    RollOff,
    FrameType,
    DVB_S2_FECFRAME_NORMAL,
    DVB_S2_FECFRAME_SHORT,
)


class ConfigValidationError(ValueError):
    """Raised when configuration is invalid."""
    pass


# Valid MODCOD combinations for DVB-S2 (simplified list)
DVB_S2_VALID_MODCOD: Dict[ModulationType, Set[CodeRate]] = {
    ModulationType.QPSK: {
        CodeRate.R_1_4, CodeRate.R_1_3, CodeRate.R_2_5, CodeRate.R_1_2,
        CodeRate.R_3_5, CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_4_5,
        CodeRate.R_5_6, CodeRate.R_8_9,
    },
    ModulationType.PSK_8: {
        CodeRate.R_3_5, CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_5_6,
        CodeRate.R_8_9,
    },
    ModulationType.APSK_16: {
        CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10,
    },
    ModulationType.APSK_32: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10,
    },
}


@dataclass
class DVBS2Config(BaseConfig):
    """Configuration for DVB-S2 demodulation.
    
    Attributes:
        modulation: Modulation type (QPSK, 8PSK, 16APSK, 32APSK)
        code_rate: Forward error correction code rate
        rolloff: Root-raised cosine roll-off factor
        frame_type: FECFRAME length (normal or short)
        symbol_rate: Symbol rate in symbols/second
        sample_rate: Sample rate in samples/second
        frequency: Carrier frequency offset in Hz (0 for baseband)
        pilot_blocks: Whether to use pilot blocks (default True)
    """
    modulation: ModulationType = ModulationType.QPSK
    code_rate: CodeRate = CodeRate.R_1_2
    rolloff: RollOff = RollOff.R_0_20
    frame_type: FrameType = FrameType.NORMAL
    symbol_rate: Optional[float] = None
    sample_rate: Optional[float] = None
    frequency: float = 0.0
    pilot_blocks: bool = True
    
    def __post_init__(self):
        """Validate configuration after creation."""
        self.validate()
    
    def validate(self) -> None:
        """Validate configuration parameters.
        
        Raises:
            ConfigValidationError: If configuration is invalid.
        """
        # Check MODCOD validity
        if not self.is_valid_modcod():
            valid_rates = DVB_S2_VALID_MODCOD.get(self.modulation, set())
            valid_names = [r.name for r in valid_rates]
            raise ConfigValidationError(
                f"Invalid MODCOD: {self.modulation.value} with {self.code_rate.name}. "
                f"Valid code rates: {valid_names}"
            )
        
        # Check symbol rate
        if self.symbol_rate is not None and self.symbol_rate <= 0:
            raise ConfigValidationError(
                f"Symbol rate must be positive, got {self.symbol_rate}"
            )
        
        # Check sample rate
        if self.sample_rate is not None:
            if self.sample_rate <= 0:
                raise ConfigValidationError(
                    f"Sample rate must be positive, got {self.sample_rate}"
                )
            # Sample rate must be at least 2x symbol rate (Nyquist)
            if self.symbol_rate is not None:
                if self.sample_rate < 2 * self.symbol_rate:
                    raise ConfigValidationError(
                        f"Sample rate ({self.sample_rate}) must be at least "
                        f"2x symbol rate ({self.symbol_rate})"
                    )
    
    def is_valid_modcod(self) -> bool:
        """Check if modulation and code rate combination is valid."""
        valid_rates = DVB_S2_VALID_MODCOD.get(self.modulation, set())
        return self.code_rate in valid_rates
    
    def get_bits_per_symbol(self) -> int:
        """Get number of bits per symbol for current modulation."""
        bits_map = {
            ModulationType.QPSK: 2,
            ModulationType.PSK_8: 3,
            ModulationType.APSK_16: 4,
            ModulationType.APSK_32: 5,
        }
        return bits_map[self.modulation]
    
    def get_frame_length(self) -> int:
        """Get FECFRAME length in bits."""
        if self.frame_type == FrameType.NORMAL:
            return DVB_S2_FECFRAME_NORMAL
        else:
            return DVB_S2_FECFRAME_SHORT
