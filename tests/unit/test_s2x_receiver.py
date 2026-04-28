"""Tests for DVB-S2X receiver."""
import numpy as np
from dvb_ng.core.types import ModulationType, CodeRate, RollOff, FrameType
from dvb_ng.standards.dvbs2x.config import DVBS2XConfig
from dvb_ng.standards.dvbs2x.receiver import DVBS2XReceiver


class TestDVBS2XReceiverCreation:
    def test_receiver_creation_with_64apsk(self):
        config = DVBS2XConfig(modulation=ModulationType.APSK_64, code_rate=CodeRate.R_3_4,
                              rolloff=RollOff.R_0_05, frame_type=FrameType.SHORT,
                              symbol_rate=1e6, sample_rate=4e6)
        rx = DVBS2XReceiver(config)
        assert rx.config == config

    def test_receiver_process_basic(self):
        config = DVBS2XConfig(modulation=ModulationType.APSK_64, code_rate=CodeRate.R_3_4,
                              frame_type=FrameType.SHORT, symbol_rate=1e6, sample_rate=4e6)
        rx = DVBS2XReceiver(config)
        sig = np.random.randn(10000) + 1j * np.random.randn(10000)
        result = rx.process(sig.astype(np.complex64))
        assert result is not None
        assert 'symbols' in result
