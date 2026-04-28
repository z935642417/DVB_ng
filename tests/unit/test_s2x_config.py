"""Tests for DVB-S2X configuration."""
import pytest
from dvb_ng.core.types import ModulationType, CodeRate
from dvb_ng.core.config import ConfigValidationError
from dvb_ng.standards.dvbs2x.config import DVBS2XConfig


class TestDVBS2XConfigCreation:
    def test_s2x_config_creation(self):
        config = DVBS2XConfig(modulation=ModulationType.QPSK, code_rate=CodeRate.R_1_2, symbol_rate=1e6, sample_rate=4e6)
        assert config.modulation == ModulationType.QPSK

    def test_64apsk_valid(self):
        config = DVBS2XConfig(modulation=ModulationType.APSK_64, code_rate=CodeRate.R_3_4, symbol_rate=1e6, sample_rate=4e6)
        assert config.is_valid_modcod()

    def test_128apsk_valid(self):
        config = DVBS2XConfig(modulation=ModulationType.APSK_128, code_rate=CodeRate.R_3_4, symbol_rate=1e6, sample_rate=4e6)
        assert config.is_valid_modcod()

    def test_256apsk_valid(self):
        config = DVBS2XConfig(modulation=ModulationType.APSK_256, code_rate=CodeRate.R_3_4, symbol_rate=1e6, sample_rate=4e6)
        assert config.is_valid_modcod()

    def test_s2x_invalid_modcod_raises(self):
        with pytest.raises(ConfigValidationError):
            DVBS2XConfig(modulation=ModulationType.APSK_256, code_rate=CodeRate.R_1_2, symbol_rate=1e6, sample_rate=4e6)

    def test_s2x_bits_per_symbol(self):
        assert DVBS2XConfig(modulation=ModulationType.APSK_64, code_rate=CodeRate.R_3_4, symbol_rate=1e6, sample_rate=4e6).get_bits_per_symbol() == 6
        assert DVBS2XConfig(modulation=ModulationType.APSK_128, code_rate=CodeRate.R_3_4, symbol_rate=1e6, sample_rate=4e6).get_bits_per_symbol() == 7
        assert DVBS2XConfig(modulation=ModulationType.APSK_256, code_rate=CodeRate.R_3_4, symbol_rate=1e6, sample_rate=4e6).get_bits_per_symbol() == 8
