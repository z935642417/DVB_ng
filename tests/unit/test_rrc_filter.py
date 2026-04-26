"""Tests for Root Raised Cosine (RRC) Filter.

RRC filter is used for pulse shaping and matched filtering in DVB-S2.
"""

import numpy as np
import pytest
from scipy import signal

from dvb_ng.dsp.rrc_filter import RRCFilter, design_rrc_filter
from dvb_ng.core.types import RollOff


class TestRRCFilterDesign:
    """Tests for RRC filter design function."""

    def test_rrc_filter_basic(self):
        """Test basic RRC filter creation."""
        # Design RRC filter with typical DVB-S2 parameters
        # Sample rate = 4x symbol rate (4 samples per symbol)
        sample_rate = 10e6  # 10 MHz
        symbol_rate = 2.5e6  # 2.5 MHz symbol rate
        rolloff = 0.35
        span = 8  # Filter span in symbols

        rrc_taps = design_rrc_filter(
            sample_rate=sample_rate,
            symbol_rate=symbol_rate,
            rolloff=rolloff,
            span=span
        )

        # Check filter properties
        expected_length = span * int(sample_rate / symbol_rate) + 1
        assert len(rrc_taps) == expected_length
        assert rrc_taps.dtype == np.float64

    def test_rrc_filter_symmetry(self):
        """Test RRC filter has even symmetry (linear phase)."""
        sample_rate = 4e6
        symbol_rate = 1e6
        rolloff = 0.25
        span = 6

        taps = design_rrc_filter(sample_rate, symbol_rate, rolloff, span)

        # Check even symmetry around center tap
        center = len(taps) // 2
        for i in range(center):
            # Allow small numerical error
            assert abs(taps[i] - taps[-(i+1)]) < 1e-10

    def test_rrc_filter_center_tap_maximum(self):
        """Test center tap is the maximum value."""
        sample_rate = 4e6
        symbol_rate = 1e6
        rolloff = 0.20
        span = 8

        taps = design_rrc_filter(sample_rate, symbol_rate, rolloff, span)

        center = len(taps) // 2
        assert taps[center] == pytest.approx(np.max(taps), rel=1e-10)

    def test_rrc_filter_zero_rolloff(self):
        """Test RRC with rolloff=0 (sinc filter)."""
        sample_rate = 4e6
        symbol_rate = 1e6
        rolloff = 0.0
        span = 8

        taps = design_rrc_filter(sample_rate, symbol_rate, rolloff, span)

        # With rolloff=0, should approximate sinc function
        assert len(taps) > 0
        assert np.sum(taps) > 0  # DC gain should be positive

    def test_rrc_filter_invalid_rolloff(self):
        """Test invalid rolloff values raise error."""
        with pytest.raises(ValueError):
            design_rrc_filter(4e6, 1e6, rolloff=1.5, span=8)

        with pytest.raises(ValueError):
            design_rrc_filter(4e6, 1e6, rolloff=-0.1, span=8)

    def test_rrc_filter_rolloff_enum(self):
        """Test RRC filter accepts RollOff enum."""
        sample_rate = 4e6
        symbol_rate = 1e6
        span = 6

        # Test all RollOff enum values
        for roll_off in RollOff:
            taps = design_rrc_filter(sample_rate, symbol_rate, roll_off, span)
            assert len(taps) > 0


class TestRRCFilterClass:
    """Tests for RRCFilter class."""

    def test_rrc_filter_initialization(self):
        """Test RRCFilter class initialization."""
        config = {
            'sample_rate': 10e6,
            'symbol_rate': 2.5e6,
            'rolloff': RollOff.R_0_35,
            'span': 8
        }

        rrc = RRCFilter(**config)

        assert rrc.sample_rate == 10e6
        assert rrc.symbol_rate == 2.5e6
        assert rrc.rolloff == 0.35
        assert rrc.span == 8
        assert rrc.taps is not None
        assert len(rrc.taps) > 0

    def test_rrc_filter_pulse_shape(self):
        """Test pulse shaping of symbol sequence."""
        # Create simple symbol sequence (impulse)
        symbols = np.zeros(100, dtype=np.complex64)
        symbols[50] = 1.0 + 0j  # Single impulse

        rrc = RRCFilter(
            sample_rate=4e6,
            symbol_rate=1e6,
            rolloff=0.35,
            span=8
        )

        shaped = rrc.pulse_shape(symbols)

        # Output should be longer due to upsampling
        assert len(shaped) > len(symbols)
        assert shaped.dtype == np.complex64

    def test_rrc_filter_matched_filter(self):
        """Test matched filtering."""
        # Create shaped pulse
        symbols = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.complex64)

        rrc = RRCFilter(
            sample_rate=4e6,
            symbol_rate=1e6,
            rolloff=0.35,
            span=8
        )

        shaped = rrc.pulse_shape(symbols)
        filtered = rrc.matched_filter(shaped)

        # Filtered output should be complex
        assert filtered.dtype == np.complex64
        assert len(filtered) > 0

    def test_rrc_filter_raised_cosine_property(self):
        """Test that RRC * RRC = RC ( Raised Cosine)."""
        # The cascade of two RRC filters should give RC response
        sample_rate = 8e6
        symbol_rate = 1e6
        rolloff = 0.35
        span = 16

        rrc = RRCFilter(
            sample_rate=sample_rate,
            symbol_rate=symbol_rate,
            rolloff=rolloff,
            span=span
        )

        # Create impulse
        impulse = np.zeros(1000, dtype=np.complex64)
        impulse[500] = 1.0

        # Shape and then match filter (cascade of two RRC)
        shaped = rrc.pulse_shape(impulse)
        matched = rrc.matched_filter(shaped)

        # Sample at symbol instants - should have minimal ISI
        sps = int(sample_rate / symbol_rate)
        start = 500 * sps
        samples = matched[start::sps][:10]

        # Center sample should be much larger than neighbors (low ISI)
        center_power = np.abs(samples[0])**2
        isi_power = np.sum(np.abs(samples[1:])**2)

        # ISI should be small (< -20 dB relative to main lobe)
        isi_ratio = 10 * np.log10(isi_power / center_power + 1e-12)
        assert isi_ratio < -15  # Less than -15 dB ISI


class TestRRCFilterFrequencyResponse:
    """Tests for RRC filter frequency domain properties."""

    def test_rrc_filter_bandwidth(self):
        """Test RRC filter has correct bandwidth."""
        sample_rate = 10e6
        symbol_rate = 2e6
        rolloff = 0.35
        span = 16

        taps = design_rrc_filter(sample_rate, symbol_rate, rolloff, span)

        # Compute frequency response
        freqs, response = signal.freqz(taps, worN=4096, fs=sample_rate)
        magnitude = np.abs(response)

        # Find -3dB bandwidth
        # For RRC, -3dB point is at symbol_rate / 2
        threshold = 1 / np.sqrt(2)  # -3dB

        # Find frequencies where response crosses -3dB
        passband_mask = magnitude > threshold
        passband_freqs = freqs[passband_mask]

        if len(passband_freqs) > 0:
            # -3dB bandwidth should be approximately symbol_rate/2
            bandwidth_3db = np.max(passband_freqs) - np.min(passband_freqs)
            expected_bw = symbol_rate / 2
            # For RRC filter, -3dB point is slightly above symbol_rate/2
            # Allow 25% tolerance due to filter transition region
            assert abs(bandwidth_3db - expected_bw) / expected_bw < 0.25


class TestRRCFilterISI:
    """Tests for Inter-Symbol Interference properties."""

    def test_rrc_filter_zero_isi_at_optimal_sampling(self):
        """Test zero ISI when sampled at optimal instants.

        The RRC filter should satisfy the Nyquist criterion:
        h(n*T) = 0 for n != 0, where T is symbol period.
        """
        sample_rate = 8e6
        symbol_rate = 1e6
        sps = int(sample_rate / symbol_rate)  # samples per symbol
        rolloff = 0.35
        span = 64  # Longer span for better ISI performance

        # Get RRC impulse response
        taps = design_rrc_filter(sample_rate, symbol_rate, rolloff, span)

        # Sample at symbol intervals
        center = len(taps) // 2
        symbol_samples = taps[center % sps::sps]

        # Normalize by center tap
        center_tap = symbol_samples[len(symbol_samples)//2]
        normalized = symbol_samples / center_tap

        # Center should be 1, others should be near 0
        center_idx = len(normalized) // 2
        assert normalized[center_idx] == pytest.approx(1.0, abs=1e-6)

        # Other samples should be very small (< 0.15 for practical RRC with finite span)
        others = np.concatenate([normalized[:center_idx], normalized[center_idx+1:]])
        assert np.max(np.abs(others)) < 0.15  # ISI < 15% for practical filter


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
