"""Tests for DVB-S2 receiver pipeline.

End-to-end tests for the complete receive chain:
IQ samples → DDC → RRC → Timing Recovery → Carrier Recovery 
→ Demapper → Deinterleaver → LDPC → BCH → BBFrame
"""

import numpy as np
import pytest

from dvb_ng.core.types import (
    ModulationType, CodeRate, RollOff, FrameType
)
from dvb_ng.core.config import DVBS2Config
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver, ReceiverError


class TestReceiverCreation:
    """Tests for receiver initialization."""
    
    def test_receiver_creation_qpsk(self):
        """Test creating receiver with QPSK config."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=10e6,
            sample_rate=40e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        
        assert receiver.config == config
        assert receiver.symbol_rate == 10e6
        assert receiver.sample_rate == 40e6
    
    def test_receiver_creation_8psk(self):
        """Test creating receiver with 8PSK config."""
        config = DVBS2Config(
            modulation=ModulationType.PSK_8,
            code_rate=CodeRate.R_2_3,
            rolloff=RollOff.R_0_25,
            frame_type=FrameType.SHORT,
            symbol_rate=10e6,
            sample_rate=40e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        assert receiver.config.modulation == ModulationType.PSK_8
    
    def test_receiver_invalid_config(self):
        """Test receiver rejects invalid config."""
        with pytest.raises(ReceiverError):
            # Missing required config parameters
            DVB_S2_Receiver(None)


class TestReceiverPipelineStages:
    """Tests for individual pipeline stages."""
    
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
    
    def test_stage_ddc(self, qpsk_config):
        """Test DDC stage processing."""
        receiver = DVB_S2_Receiver(qpsk_config)
        
        # Create test signal at IF
        fs = 4e6
        fc = 1e6  # IF frequency
        t = np.arange(1000) / fs
        if_signal = np.cos(2 * np.pi * fc * t).astype(np.float32)
        
        # Process through DDC
        baseband = receiver._stage_ddc(if_signal, if_frequency=fc)
        
        assert baseband.dtype == np.complex64
        assert len(baseband) > 0
    
    def test_stage_matched_filter(self, qpsk_config):
        """Test matched filter stage."""
        receiver = DVB_S2_Receiver(qpsk_config)
        
        # Create test baseband signal
        samples = np.random.randn(1000) + 1j * np.random.randn(1000)
        samples = samples.astype(np.complex64)
        
        # Process through matched filter
        filtered = receiver._stage_matched_filter(samples)
        
        assert filtered.dtype == np.complex64
        assert len(filtered) == len(samples)
    
    def test_stage_timing_recovery(self, qpsk_config):
        """Test timing recovery stage."""
        receiver = DVB_S2_Receiver(qpsk_config)
        
        # Create test symbols at 4 samples per symbol
        num_symbols = 100
        sps = 4
        symbols = np.random.choice([1+1j, -1+1j, 1-1j, -1-1j], num_symbols)
        symbols = symbols / np.sqrt(2)
        
        # Upsample
        samples = np.zeros(num_symbols * sps, dtype=np.complex64)
        samples[::sps] = symbols
        
        # Add some noise
        samples += 0.01 * (np.random.randn(len(samples)) + 
                          1j * np.random.randn(len(samples)))
        
        # Process through timing recovery
        recovered = receiver._stage_timing_recovery(samples)
        
        assert recovered.dtype == np.complex64
        # Should output approximately one sample per symbol
        assert abs(len(recovered) - num_symbols) < 10
    
    def test_stage_carrier_recovery(self, qpsk_config):
        """Test carrier recovery stage."""
        receiver = DVB_S2_Receiver(qpsk_config)
        
        # Create QPSK symbols with frequency offset
        num_symbols = 500
        freq_offset = 0.01  # Normalized frequency
        
        symbols = np.array([1+1j, -1+1j, 1-1j, -1-1j] * (num_symbols // 4))
        symbols = symbols / np.sqrt(2)
        
        # Apply frequency offset
        t = np.arange(num_symbols)
        offset_signal = symbols * np.exp(1j * 2 * np.pi * freq_offset * t)
        
        # Process through carrier recovery
        corrected = receiver._stage_carrier_recovery(offset_signal)
        
        assert corrected.dtype == np.complex64
        assert len(corrected) == len(offset_signal)
    
    def test_stage_demapper(self, qpsk_config):
        """Test demapper stage."""
        receiver = DVB_S2_Receiver(qpsk_config)
        
        # Create QPSK symbols
        symbols = np.array([1+1j, -1-1j, 1-1j, -1+1j]) / np.sqrt(2)
        
        # Hard demap
        bits = receiver._stage_demapper(symbols, soft=False)
        
        assert bits.dtype == np.uint8
        assert len(bits) == len(symbols) * 2  # QPSK = 2 bits per symbol
    
    def test_stage_ldpc_decode(self, qpsk_config):
        """Test LDPC decode stage."""
        receiver = DVB_S2_Receiver(qpsk_config)
        
        # Create fake LLR data (short frame, rate 1/2: 16200 bits)
        frame_length = 16200
        llr = np.random.randn(frame_length).astype(np.float32)
        
        # Decode (may not succeed with random data, but shouldn't crash)
        result = receiver._stage_ldpc_decode(llr)
        
        assert isinstance(result, np.ndarray)
        # Output should be shorter (information bits only)
        # For short frame rate 1/2: k = 16200 * 1/2 = 8100 info bits
        # Plus BCH parity, minus BCH correction...


class TestReceiverProcess:
    """Tests for complete receiver processing."""
    
    @pytest.fixture
    def qpsk_short_config(self):
        """Create QPSK short frame configuration."""
        return DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
    
    def test_process_empty_signal(self, qpsk_short_config):
        """Test processing empty signal raises error."""
        receiver = DVB_S2_Receiver(qpsk_short_config)
        
        with pytest.raises(ReceiverError):
            receiver.process(np.array([]))
    
    def test_process_short_signal(self, qpsk_short_config):
        """Test processing very short signal raises error."""
        receiver = DVB_S2_Receiver(qpsk_short_config)
        
        # Signal too short for any meaningful processing
        short_signal = np.array([1+1j, 2+2j], dtype=np.complex64)
        
        with pytest.raises(ReceiverError):
            receiver.process(short_signal)
    
    def test_process_complex_baseband(self, qpsk_short_config):
        """Test processing complex baseband signal."""
        receiver = DVB_S2_Receiver(qpsk_short_config)
        
        # Generate a frame worth of symbols
        # Short frame at rate 1/2: 16200 bits = 8100 symbols (QPSK)
        num_symbols = 8100 + 100  # Extra for synchronization
        
        # Create QPSK symbols
        symbols = np.random.choice([1+1j, -1+1j, 1-1j, -1-1j], num_symbols)
        symbols = symbols.astype(np.complex64) / np.sqrt(2)
        
        # Upsample to 4 samples per symbol
        sps = 4
        samples = np.zeros(num_symbols * sps, dtype=np.complex64)
        samples[::sps] = symbols
        
        # Add small noise
        samples += 0.01 * (np.random.randn(len(samples)) + 
                          1j * np.random.randn(len(samples)))
        
        # Process
        result = receiver.process(samples)
        
        # Should return BBFrame data
        assert result is not None
        assert isinstance(result, dict)
    
    def test_process_with_if_frequency(self, qpsk_short_config):
        """Test processing with IF frequency conversion."""
        receiver = DVB_S2_Receiver(qpsk_short_config)
        
        # Create real IF signal
        fs = 4e6
        fc = 1e6
        num_samples = 10000
        t = np.arange(num_samples) / fs
        
        # Simple carrier at IF
        if_signal = np.cos(2 * np.pi * fc * t).astype(np.float32)
        
        # Process with IF frequency specified
        result = receiver.process_if(if_signal, if_frequency=fc)
        
        assert result is not None


class TestReceiverStatus:
    """Tests for receiver status and diagnostics."""
    
    def test_get_status(self):
        """Test getting receiver status."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        status = receiver.get_status()
        
        assert isinstance(status, dict)
        assert 'config' in status
        assert 'modulation' in status['config']
        assert 'code_rate' in status['config']
    
    def test_reset(self):
        """Test resetting receiver state."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            rolloff=RollOff.R_0_20,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        receiver.reset()
        
        # After reset, state should be cleared
        status = receiver.get_status()
        assert status is not None


class TestReceiverSNREstimation:
    """Tests for SNR estimation."""
    
    def test_estimate_snr_clean_signal(self):
        """Test SNR estimation with clean signal."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        
        # Create clean QPSK signal
        symbols = np.array([1+1j, -1+1j, 1-1j, -1-1j] * 100) / np.sqrt(2)
        
        snr = receiver.estimate_snr(symbols)
        
        # Clean signal should have high SNR
        assert snr > 20  # dB
    
    def test_estimate_snr_noisy_signal(self):
        """Test SNR estimation with noisy signal."""
        config = DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        
        receiver = DVB_S2_Receiver(config)
        
        # Create noisy QPSK signal
        symbols = np.array([1+1j, -1+1j, 1-1j, -1-1j] * 100) / np.sqrt(2)
        noise = 0.3 * (np.random.randn(len(symbols)) + 
                      1j * np.random.randn(len(symbols)))
        noisy = symbols + noise
        
        snr = receiver.estimate_snr(noisy)
        
        # Noisy signal should have lower SNR
        assert snr < 15  # dB
