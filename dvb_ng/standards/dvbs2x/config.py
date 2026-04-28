"""DVB-S2X configuration management."""
from typing import Set, Dict
from dvb_ng.core.types import ModulationType, CodeRate
from dvb_ng.core.config import DVBS2Config

DVB_S2X_VALID_MODCOD: Dict[ModulationType, Set[CodeRate]] = {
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
    ModulationType.APSK_64: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10,
    },
    ModulationType.APSK_128: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9,
    },
    ModulationType.APSK_256: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
    },
}


class DVBS2XConfig(DVBS2Config):
    """DVB-S2X configuration. Extends DVB-S2 with 64/128/256APSK and 0.05/0.10/0.15 roll-off."""

    def is_valid_modcod(self) -> bool:
        valid_rates = DVB_S2X_VALID_MODCOD.get(self.modulation, set())
        return self.code_rate in valid_rates

    def validate(self) -> None:
        from dvb_ng.core.config import ConfigValidationError
        if not self.is_valid_modcod():
            valid_rates = DVB_S2X_VALID_MODCOD.get(self.modulation, set())
            valid_names = [r.name for r in valid_rates]
            raise ConfigValidationError(
                f"Invalid MODCOD: {self.modulation.value} with {self.code_rate.name}. "
                f"Valid code rates: {valid_names}"
            )
        if self.symbol_rate is not None and self.symbol_rate <= 0:
            raise ConfigValidationError(
                f"Symbol rate must be positive, got {self.symbol_rate}"
            )
        if self.sample_rate is not None:
            if self.sample_rate <= 0:
                raise ConfigValidationError(
                    f"Sample rate must be positive, got {self.sample_rate}"
                )
            if self.symbol_rate is not None:
                if self.sample_rate < 2 * self.symbol_rate:
                    raise ConfigValidationError(
                        f"Sample rate ({self.sample_rate}) must be at least "
                        f"2x symbol rate ({self.symbol_rate})"
                    )

    def get_bits_per_symbol(self) -> int:
        bits_map = {
            ModulationType.QPSK: 2, ModulationType.PSK_8: 3,
            ModulationType.APSK_16: 4, ModulationType.APSK_32: 5,
            ModulationType.APSK_64: 6, ModulationType.APSK_128: 7,
            ModulationType.APSK_256: 8,
        }
        return bits_map[self.modulation]
