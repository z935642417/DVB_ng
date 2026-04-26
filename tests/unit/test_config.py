"""Tests for DVB-S2 configuration management."""

import pytest
from dataclasses import dataclass
from typing import Optional

from dvb_ng.core.config import DVBS2Config, ConfigValidationError
from dvb_ng.core.types import ModulationType, CodeRate, RollOff, FrameType


def test_dvbs2_config_creation():
    """Test basic DVB-S2 config creation."""
    config = DVBS2Config(
        modulation=ModulationType.QPSK,
        code_rate=CodeRate.R_1_2,
        rolloff=RollOff.R_0_20,
        frame_type=FrameType.NORMAL,
        symbol_rate=10e6,
        sample_rate=40e6,
    )
    assert config.modulation == ModulationType.QPSK
    assert config.code_rate == CodeRate.R_1_2
    assert config.rolloff == RollOff.R_0_20


def test_dvbs2_config_validation_invalid_modcod():
    """Test validation rejects invalid MODCOD combinations."""
    # QPSK 9/10 is invalid in DVB-S2
    with pytest.raises(ConfigValidationError):
        DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_9_10,
            rolloff=RollOff.R_0_20,
        )


def test_dvbs2_config_validation_valid_modcod():
    """Test validation accepts valid MODCOD combinations."""
    # Should not raise
    config = DVBS2Config(
        modulation=ModulationType.QPSK,
        code_rate=CodeRate.R_1_2,
        rolloff=RollOff.R_0_20,
    )
    assert config.is_valid_modcod()


def test_dvbs2_config_symbol_rate_validation():
    """Test symbol rate must be positive."""
    with pytest.raises(ConfigValidationError):
        DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=-10e6,
        )


def test_dvbs2_config_sample_rate_ratio():
    """Test sample rate must be >= 2x symbol rate."""
    with pytest.raises(ConfigValidationError):
        DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=10e6,
            sample_rate=15e6,  # Less than 2x symbol rate
        )


def test_dvbs2_config_bits_per_symbol():
    """Test bits per symbol calculation."""
    config_qpsk = DVBS2Config(modulation=ModulationType.QPSK, code_rate=CodeRate.R_1_2)
    assert config_qpsk.get_bits_per_symbol() == 2
    
    config_8psk = DVBS2Config(modulation=ModulationType.PSK_8, code_rate=CodeRate.R_2_3)
    assert config_8psk.get_bits_per_symbol() == 3
    
    config_16apsk = DVBS2Config(modulation=ModulationType.APSK_16, code_rate=CodeRate.R_3_4)
    assert config_16apsk.get_bits_per_symbol() == 4
    
    config_32apsk = DVBS2Config(modulation=ModulationType.APSK_32, code_rate=CodeRate.R_3_4)
    assert config_32apsk.get_bits_per_symbol() == 5


def test_dvbs2_config_frame_length():
    """Test frame length calculation."""
    config_normal = DVBS2Config(
        modulation=ModulationType.QPSK,
        code_rate=CodeRate.R_1_2,
        frame_type=FrameType.NORMAL
    )
    assert config_normal.get_frame_length() == 64800
    
    config_short = DVBS2Config(
        modulation=ModulationType.QPSK,
        code_rate=CodeRate.R_1_2,
        frame_type=FrameType.SHORT
    )
    assert config_short.get_frame_length() == 16200
