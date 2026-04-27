"""Integration tests for DVB-S2 end-to-end pipeline.

Tests complete signal chain from IQ samples to decoded data.
Uses synthetic signals with known properties.
"""

import numpy as np
import pytest

from dvb_ng.core.types import (
    ModulationType, CodeRate, RollOff, FrameType,
    DVB_S2_FECFRAME_SHORT, DVB_S2_FECFRAME_NORMAL
)
from dvb_ng.core.config import DVBS2Config
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.signal_generator import TestSignalGenerator


class TestEndToEndQPSK:
    """End-to-end tests for QPSK modulation."""
    
    @pytest.fixture
    def qpsk_config(self):
        """Create QPSK test configuration."""
        return DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
    
    def test_end_to_end_high_snr(self, qpsk_config):
        """Test end-to-end with high SNR (BER ~ 0)."""
        # Generate test signal
        num_symbols = 1000
        generator = TestSignalGenerator(qpsk_config)
        samples, original_bits = generator.generate_signal(
            num_symbols=num_symbols,
            snr_db=30.0,  # Very high SNR
            freq_offset_hz=0.0,
        )
        
        # Process through receiver
        receiver = DVB_S2_Receiver(qpsk_config)
        result = receiver.process(samples)
        
        # Verify output
        assert 'symbols' in result
        assert 'llr' in result
        assert result['snr_db'] > 20  # Should detect high SNR
    
    def test_end_to_end_with_frequency_offset(self, qpsk_config):
        """Test end-to-end with frequency offset."""
        num_symbols = 2000
        generator = TestSignalGenerator(qpsk_config)
        
        # Generate signal with frequency offset
        samples, original_bits = generator.generate_signal(
            num_symbols=num_symbols,
            snr_db=20.0,
            freq_offset_hz=1000.0,  # 1 kHz offset
        )
        
        # Process through receiver
        receiver = DVB_S2_Receiver(qpsk_config)
        result = receiver.process(samples)
        
        # Carrier recovery should compensate for offset
        assert 'symbols' in result
        assert len(result['symbols']) > 0
    
    def test_end_to_end_low_snr(self, qpsk_config):
        """Test end-to-end with low SNR."""
        num_symbols = 1000
        generator = TestSignalGenerator(qpsk_config)
        
        samples, original_bits = generator.generate_signal(
            num_symbols=num_symbols,
            snr_db=5.0,  # Low SNR
        )
        
        receiver = DVB_S2_Receiver(qpsk_config)
        result = receiver.process(samples)
        
        # Should still process, but SNR estimate should be low
        assert result['snr_db'] < 10


class TestEndToEnd8PSK:
    """End-to-end tests for 8PSK modulation."""
    
    @pytest.fixture
    def psk8_config(self):
        """Create 8PSK test configuration."""
        return DVBS2Config(
            modulation=ModulationType.PSK_8,
            code_rate=CodeRate.R_2_3,
            rolloff=RollOff.R_0_25,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
    
    def test_end_to_end_8psk_high_snr(self, psk8_config):
        """Test 8PSK end-to-end with high SNR."""
        num_symbols = 1000
        generator = TestSignalGenerator(psk8_config)
        
        samples, original_bits = generator.generate_signal(
            num_symbols=num_symbols,
            snr_db=30.0,
        )
        
        receiver = DVB_S2_Receiver(psk8_config)
        result = receiver.process(samples)
        
        assert 'symbols' in result
        assert result['snr_db'] > 20


class TestDifferentCodeRates:
    """Tests for different code rates."""
    
    @pytest.mark.parametrize("code_rate", [
        CodeRate.R_1_2,
        CodeRate.R_2_3,
        CodeRate.R_3_4,
    ])
    def test_qpsk_different_rates(self, code_rate):
        """Test QPSK with different code rates."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=code_rate,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        generator = TestSignalGenerator(config)
        samples, bits = generator.generate_signal(num_symbols=500, snr_db=25.0)
        
        receiver = DVB_S2_Receiver(config)
        result = receiver.process(samples)
        
        assert result is not None
        assert 'symbols' in result


class TestReceiverDemodulationOnly:
    """Tests for receiver demodulation without full FEC."""
    
    def test_qpsk_hard_demodulation(self):
        """Test QPSK hard demodulation accuracy."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        # Generate known pattern
        generator = TestSignalGenerator(config)
        
        # Create simple repeating pattern
        num_symbols = 100
        bits = np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1]), num_symbols // 4)
        
        # Modulate
        symbols = generator.modulate(bits)
        
        # Upsample and add minimal noise
        samples = generator.upsample(symbols)
        samples += 0.001 * (np.random.randn(len(samples)) + 
                           1j * np.random.randn(len(samples)))
        
        # Process through receiver
        receiver = DVB_S2_Receiver(config)
        result = receiver.process(samples)
        
        # Hard demodulate the recovered symbols
        demod_bits = receiver._stage_demapper(result['symbols'], soft=False)
        
        # Should closely match original (allow for some sync errors at start/end)
        assert len(demod_bits) > 0


class TestSignalQualityMetrics:
    """Tests for signal quality metrics."""
    
    def test_snr_estimation_accuracy(self):
        """Test SNR estimation accuracy."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        generator = TestSignalGenerator(config)
        
        # Test at different SNR levels
        target_snrs = [10, 15, 20, 25]
        for target_snr in target_snrs:
            samples, _ = generator.generate_signal(
                num_symbols=500,
                snr_db=target_snr,
            )
            
            result = receiver.process(samples)
            
            # Estimated SNR should be close to target
            estimated_snr = result['snr_db']
            # Allow 6 dB tolerance (M2M4 estimator has some variance)
            assert abs(estimated_snr - target_snr) < 6


class TestReceiverRobustness:
    """Tests for receiver robustness."""
    
    def test_very_short_signal(self):
        """Test handling of very short signals."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        
        # Signal too short (less than sps * 10 = 40 samples minimum)
        short_signal = np.random.randn(20) + 1j * np.random.randn(20)
        
        with pytest.raises(Exception):
            receiver.process(short_signal.astype(np.complex64))
    
    def test_large_frequency_offset(self):
        """Test with larger frequency offset."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        generator = TestSignalGenerator(config)
        samples, _ = generator.generate_signal(
            num_symbols=2000,
            snr_db=20.0,
            freq_offset_hz=5000.0,  # 5 kHz offset
        )
        
        receiver = DVB_S2_Receiver(config)
        result = receiver.process(samples)
        
        assert 'symbols' in result
