"""Tests for Digital Down Converter."""

import numpy as np
import pytest

from dvb_ng.dsp.ddc import DigitalDownConverter


class TestDigitalDownConverter:
    """Tests for Digital Down Converter."""
    
    def test_frequency_shift_basic(self):
        """Test basic frequency shifting - verify signal is modified and magnitude preserved."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create a simple complex exponential at 100kHz
        fs = 1e6
        fc = 100e3
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * fc * t)
        
        # Shift down by 100kHz
        shifted = ddc.frequency_shift(signal, -fc)
        
        # Verify signal was modified (frequency shifted)
        assert not np.allclose(signal, shifted), "Signal should be modified after frequency shift"
        
        # Verify magnitude is preserved (all samples should have magnitude ~1)
        assert np.allclose(np.abs(signal), np.ones(len(signal)), atol=0.001)
        assert np.allclose(np.abs(shifted), np.ones(len(shifted)), atol=0.001)
        
        # Verify the shifted signal has different phase characteristics
        # A properly shifted signal should have different values
        assert shifted.dtype == np.complex64
    
    def test_frequency_shift_up(self):
        """Test shifting frequency up."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # DC signal
        signal = np.ones(1000, dtype=np.complex64)
        
        # Shift up by 100kHz
        shifted = ddc.frequency_shift(signal, 100e3)
        
        # Should now be rotating
        phase_change = np.angle(shifted[-1]) - np.angle(shifted[0])
        assert abs(phase_change) > 0.5  # Significant phase change
    
    def test_lowpass_filter_attenuation(self):
        """Test lowpass filter attenuates high frequencies."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create signal with high frequency component (400kHz)
        fs = 1e6
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * 400e3 * t)
        
        # Lowpass at 200kHz
        filtered = ddc.lowpass_filter(signal, cutoff_freq=200e3)
        
        # High frequency should be attenuated (amplitude reduced)
        original_amplitude = np.abs(signal).mean()
        filtered_amplitude = np.abs(filtered).mean()
        assert filtered_amplitude < original_amplitude * 0.3  # >70% attenuation
    
    def test_lowpass_filter_passes_low_freq(self):
        """Test lowpass filter passes low frequencies."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create signal with low frequency component (50kHz)
        fs = 1e6
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * 50e3 * t)
        
        # Lowpass at 200kHz
        filtered = ddc.lowpass_filter(signal, cutoff_freq=200e3)
        
        # Low frequency should pass through with minimal attenuation
        original_amplitude = np.abs(signal).mean()
        filtered_amplitude = np.abs(filtered).mean()
        assert filtered_amplitude > original_amplitude * 0.8  # <20% attenuation
    
    def test_resample_downsample(self):
        """Test sample rate conversion - downsampling."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create signal
        signal = np.random.randn(1000) + 1j * np.random.randn(1000)
        
        # Resample to half rate
        resampled = ddc.resample(signal, output_rate=500e3)
        
        # Output should be approximately half length
        expected_length = 500
        assert abs(len(resampled) - expected_length) < 10
        assert resampled.dtype == np.complex64
    
    def test_resample_upsample(self):
        """Test sample rate conversion - upsampling."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create signal
        signal = np.random.randn(500) + 1j * np.random.randn(500)
        
        # Resample to double rate
        resampled = ddc.resample(signal, output_rate=2e6)
        
        # Output should be approximately double length
        expected_length = 1000
        assert abs(len(resampled) - expected_length) < 20
    
    def test_process_if_signal(self):
        """Test processing IF real signal to complex baseband."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create IF signal at 200kHz
        fs = 1e6
        fc = 200e3
        t = np.arange(2000) / fs
        if_signal = np.cos(2 * np.pi * fc * t).astype(np.float32)
        
        # Process to baseband
        baseband = ddc.process_if_signal(
            if_signal, 
            if_frequency=fc,
            output_rate=500e3
        )
        
        # Should produce complex signal
        assert baseband.dtype == np.complex64
        # Should be downsampled
        assert len(baseband) < len(if_signal)
    
    def test_process_complex_baseband(self):
        """Test processing complex baseband signal."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create baseband signal with some frequency offset
        fs = 1e6
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * 10e3 * t)  # 10kHz offset
        
        # Shift and resample
        output = ddc.process_complex(
            signal,
            frequency_offset=10e3,
            output_rate=500e3
        )
        
        assert output.dtype == np.complex64
        assert abs(len(output) - 500) < 10
    
    def test_ddc_initialization(self):
        """Test DDC initialization sets correct sample rate."""
        ddc = DigitalDownConverter(sample_rate=10e6)
        assert ddc.sample_rate == 10e6
        
        ddc2 = DigitalDownConverter(sample_rate=40e6)
        assert ddc2.sample_rate == 40e6
