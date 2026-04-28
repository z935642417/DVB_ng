"""Tests for abstract base classes and extended types."""
import pytest
from dvb_ng.core.types import ModulationType, RollOff


class TestExtendedTypes:
    def test_new_modulation_types_exist(self):
        """Test 64/128/256APSK are in ModulationType."""
        assert ModulationType.APSK_64.value == "64APSK"
        assert ModulationType.APSK_128.value == "128APSK"
        assert ModulationType.APSK_256.value == "256APSK"

    def test_new_rolloff_values_exist(self):
        """Test 0.05/0.10/0.15 roll-off factors."""
        assert RollOff.R_0_05.value == 0.05
        assert RollOff.R_0_10.value == 0.10
        assert RollOff.R_0_15.value == 0.15
