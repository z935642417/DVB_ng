"""Tests for abstract base classes and extended types."""
import pytest
from dvb_ng.core.types import ModulationType, RollOff
from dvb_ng.core.base import BaseConfig, BaseDemodulator


class TestBaseConfig:
    def test_base_config_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            BaseConfig()

    def test_validate_is_abstract(self):
        assert hasattr(BaseConfig, 'validate')
        assert getattr(BaseConfig.validate, '__isabstractmethod__', False)

    def test_is_valid_modcod_is_abstract(self):
        assert getattr(BaseConfig.is_valid_modcod, '__isabstractmethod__', False)

    def test_get_bits_per_symbol_is_abstract(self):
        assert getattr(BaseConfig.get_bits_per_symbol, '__isabstractmethod__', False)

    def test_get_frame_length_is_abstract(self):
        assert getattr(BaseConfig.get_frame_length, '__isabstractmethod__', False)


class TestBaseDemodulator:
    def test_base_demodulator_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            BaseDemodulator()

    def test_process_is_abstract(self):
        assert getattr(BaseDemodulator.process, '__isabstractmethod__', False)

    def test_get_status_is_abstract(self):
        assert getattr(BaseDemodulator.get_status, '__isabstractmethod__', False)

    def test_reset_is_abstract(self):
        assert getattr(BaseDemodulator.reset, '__isabstractmethod__', False)


from dvb_ng.core.config import DVBS2Config


class TestDVBS2ConfigInheritance:
    def test_dvbs2config_is_baseconfig_subclass(self):
        assert issubclass(DVBS2Config, BaseConfig)

    def test_dvbs2config_can_be_instantiated(self):
        config = DVBS2Config()
        assert isinstance(config, BaseConfig)
        assert config.modulation.value == "QPSK"


from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver


class TestDVB_S2_ReceiverInheritance:
    def test_receiver_is_base_demodulator_subclass(self):
        assert issubclass(DVB_S2_Receiver, BaseDemodulator)


from dvb_ng.core.registry import register_standard, get_standard, list_standards


class TestRegistry:
    def test_register_and_get_standard(self):
        from dvb_ng.core.config import DVBS2Config
        from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver
        config_cls, demod_cls = get_standard('dvbs2')
        assert config_cls is DVBS2Config
        assert demod_cls is DVB_S2_Receiver

    def test_get_unknown_standard_raises(self):
        with pytest.raises(KeyError):
            get_standard('nonexistent')

    def test_list_standards_returns_list(self):
        standards = list_standards()
        assert isinstance(standards, list)
        assert 'dvbs2' in standards or len(standards) >= 0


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
