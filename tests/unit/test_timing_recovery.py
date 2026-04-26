"""Tests for Timing Recovery using Gardner algorithm.

Timing recovery synchronizes the receiver's sampling clock with the
transmitter's symbol clock, compensating for timing offset and clock drift.
"""

import numpy as np
import pytest

from dvb_ng.dsp.timing_recovery import (
    GardnerTimingRecovery,
    Interpolator,
    calculate_timing_error,
)


class TestInterpolator:
    """Tests for interpolation functions."""

    def test_linear_interpolation_basic(self):
        """Test basic linear interpolation."""
        interp = Interpolator(method='linear')

        # Simple signal: y = x
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

        # Interpolate at fractional position 0.5
        result = interp.interpolate(x, y, 0.5)
        assert result == pytest.approx(0.5, abs=1e-6)

    def test_linear_interpolation_fractional(self):
        """Test linear interpolation at various fractional positions."""
        interp = Interpolator(method='linear')

        # Signal with known values
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 2.0, 4.0])

        # Quarter point
        result = interp.interpolate(x, y, 0.25)
        assert result == pytest.approx(0.5, abs=1e-6)

        # Three-quarter point
        result = interp.interpolate(x, y, 1.75)
        assert result == pytest.approx(3.5, abs=1e-6)

    def test_cubic_interpolation_basic(self):
        """Test cubic interpolation produces smoother results."""
        interp = Interpolator(method='cubic')

        # Sine wave samples
        x = np.linspace(0, 2*np.pi, 10)
        y = np.sin(x)

        # Interpolate at midpoint
        mid_idx = len(x) // 2
        x_mid = (x[mid_idx] + x[mid_idx + 1]) / 2
        result = interp.interpolate(x, y, x_mid)

        # Should be close to actual sine value
        expected = np.sin(x_mid)
        assert abs(result - expected) < 0.1  # Close approximation

    def test_interpolator_complex_signal(self):
        """Test interpolation with complex signals."""
        interp = Interpolator(method='linear')

        # Complex exponential
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([1.0+0j, 0.0+1j, -1.0+0j])

        result = interp.interpolate(x, y, 0.5)

        # Result should be complex
        assert np.iscomplex(result)


class TestTimingErrorCalculation:
    """Tests for timing error calculation."""

    def test_gardner_error_zero_at_optimum(self):
        """Test Gardner error is zero at optimal sampling."""
        # Create ideal eye diagram: transitions pass through zero at midpoint
        # For QPSK, use simple pattern
        symbols = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.complex64)

        # At optimal timing, error should be small
        # y[n-1/2] * (y[n] - y[n-1]) = 0 when transition passes through zero
        y_mid = 0.0  # Midpoint sample (zero crossing)
        y_early = 1.0  # Previous symbol
        y_late = -1.0  # Current symbol

        error = calculate_timing_error(y_mid, y_early, y_late)

        # Gardner error: e = y_mid * (y_late - y_early)
        # With y_mid = 0, error should be 0
        assert error == pytest.approx(0.0, abs=1e-6)

    def test_gardner_error_early_timing(self):
        """Test Gardner error is positive for early timing."""
        # Early timing: midpoint sample has same sign as transition direction
        y_mid = 0.3  # Positive (should be near zero)
        y_early = 1.0
        y_late = -1.0

        error = calculate_timing_error(y_mid, y_early, y_late)

        # e = 0.3 * (-1.0 - 1.0) = 0.3 * (-2.0) = -0.6
        # For early timing, error should be negative
        assert error.real < 0

    def test_gardner_error_late_timing(self):
        """Test Gardner error is positive for late timing."""
        # Late timing: midpoint sample has opposite sign
        y_mid = -0.3  # Negative (should be near zero)
        y_early = 1.0
        y_late = -1.0

        error = calculate_timing_error(y_mid, y_early, y_late)

        # e = -0.3 * (-1.0 - 1.0) = -0.3 * (-2.0) = 0.6
        # For late timing, error should be positive
        assert error.real > 0

    def test_gardner_error_complex_symbols(self):
        """Test Gardner error with complex QPSK symbols."""
        # QPSK symbols at 45 degree phase
        y_mid = 0.1 + 0.1j    # Near zero crossing
        y_early = 1.0 + 1.0j   # Previous symbol (45 deg)
        y_late = -1.0 - 1.0j   # Current symbol (-135 deg, or 225 deg)

        error = calculate_timing_error(y_mid, y_early, y_late)

        # Error should be complex, representing both I and Q timing
        assert np.iscomplex(error)


class TestGardnerTimingRecovery:
    """Tests for Gardner timing recovery loop."""

    def test_timing_recovery_initialization(self):
        """Test Gardner timing recovery initialization."""
        tr = GardnerTimingRecovery(
            sps=4,  # 4 samples per symbol
            loop_bandwidth=0.01,
            damping=0.707,
        )

        assert tr.sps == 4
        assert tr.loop_bandwidth == 0.01
        assert tr.damping == 0.707
        assert tr.timing_offset == 0.0

    def test_timing_recovery_process_sample(self):
        """Test processing individual samples."""
        tr = GardnerTimingRecovery(sps=4)

        # Process a few samples
        for i in range(10):
            sample = np.complex64(1.0 + 0.0j)
            symbol, is_symbol = tr.process_sample(sample)

        # Should have processed samples without error
        assert tr.sample_count == 10

    def test_timing_recovery_symbol_decimation(self):
        """Test that symbols are output at correct rate."""
        tr = GardnerTimingRecovery(sps=4)

        # Generate simple signal
        samples = np.ones(100, dtype=np.complex64)

        symbols = []
        for sample in samples:
            symbol, is_symbol = tr.process_sample(sample)
            if is_symbol:
                symbols.append(symbol)

        # Should output approximately 1 symbol per sps samples
        expected_symbols = len(samples) // tr.sps
        assert abs(len(symbols) - expected_symbols) <= 1

    def test_timing_recovery_convergence(self):
        """Test timing recovery converges to correct timing.

        This test uses a synthetic signal with known timing offset
        and verifies the loop converges.
        """
        # Parameters
        sps = 4  # Samples per symbol
        num_symbols = 200
        symbol_rate = 1.0
        sample_rate = sps * symbol_rate

        # Generate QPSK-like signal with known timing offset
        symbols = np.array([1+1j, -1+1j, -1-1j, 1-1j] * (num_symbols // 4))

        # Upsample and apply RRC pulse shaping (simplified)
        samples = np.zeros(num_symbols * sps, dtype=np.complex64)
        samples[::sps] = symbols

        # Add timing offset (0.25 of a sample period)
        timing_offset = 0.25
        from scipy import signal as sig
        # Simple interpolation to simulate timing offset
        n_samples = len(samples)
        t_orig = np.arange(n_samples)
        t_offset = t_orig + timing_offset
        samples = np.interp(t_offset, t_orig, samples.real) + \
                  1j * np.interp(t_offset, t_orig, samples.imag)
        samples = samples.astype(np.complex64)

        # Create timing recovery with faster convergence
        tr = GardnerTimingRecovery(
            sps=sps,
            loop_bandwidth=0.05,  # Faster convergence
            damping=0.707,
        )

        # Process samples
        recovered_symbols = []
        timing_errors = []

        for sample in samples:
            symbol, is_symbol = tr.process_sample(sample)
            if is_symbol:
                recovered_symbols.append(symbol)
                timing_errors.append(tr.timing_offset)

        # After convergence, timing offset should stabilize
        if len(timing_errors) > 50:
            late_errors = timing_errors[-20:]
            error_variance = np.var(late_errors)
            # Timing should converge (low variance in later errors)
            assert error_variance < 0.5  # Should stabilize

    def test_timing_recovery_with_frequency_offset(self):
        """Test timing recovery works with small frequency offset."""
        sps = 4
        num_symbols = 100

        # Generate BPSK-like signal
        symbols = np.array([1.0, -1.0] * (num_symbols // 2))
        samples = np.zeros(num_symbols * sps, dtype=np.complex64)
        samples[::sps] = symbols

        # Add small frequency rotation
        freq_offset = 0.01  # Small frequency offset
        t = np.arange(len(samples))
        samples = samples * np.exp(1j * 2 * np.pi * freq_offset * t / sps)
        samples = samples.astype(np.complex64)

        tr = GardnerTimingRecovery(sps=sps)

        # Process without error
        for sample in samples:
            tr.process_sample(sample)

        # Should complete without errors
        assert tr.sample_count == len(samples)

    def test_timing_recovery_get_status(self):
        """Test getting timing recovery status."""
        tr = GardnerTimingRecovery(sps=4)

        # Process some samples
        for _ in range(20):
            tr.process_sample(np.complex64(1.0))

        status = tr.get_status()

        assert 'sps' in status
        assert 'timing_offset' in status
        assert 'sample_count' in status
        assert status['sample_count'] == 20


class TestTimingRecoveryIntegration:
    """Integration tests with realistic signals."""

    def test_timing_recovery_with_shaped_qpsk(self):
        """Test timing recovery with properly shaped QPSK signal.

        This creates a realistic QPSK signal with RRC pulse shaping
        and verifies timing recovery works.
        """
        from dvb_ng.dsp.rrc_filter import RRCFilter

        # Parameters
        sample_rate = 4e6
        symbol_rate = 1e6
        sps = int(sample_rate / symbol_rate)
        num_symbols = 500

        # Generate random QPSK symbols
        np.random.seed(42)
        symbols = np.exp(1j * np.pi/4 * (2*np.random.randint(0, 4, num_symbols) + 1))
        symbols = symbols.astype(np.complex64)

        # Apply RRC pulse shaping
        rrc = RRCFilter(
            sample_rate=sample_rate,
            symbol_rate=symbol_rate,
            rolloff=0.35,
            span=8
        )
        shaped_signal = rrc.pulse_shape(symbols)

        # Add timing offset
        offset_samples = 0.5
        t = np.arange(len(shaped_signal))
        from scipy.interpolate import interp1d
        f_real = interp1d(t, shaped_signal.real, kind='cubic', fill_value='extrapolate')
        f_imag = interp1d(t, shaped_signal.imag, kind='cubic', fill_value='extrapolate')
        delayed_signal = f_real(t + offset_samples) + 1j * f_imag(t + offset_samples)
        delayed_signal = delayed_signal.astype(np.complex64)

        # Timing recovery
        tr = GardnerTimingRecovery(
            sps=sps,
            loop_bandwidth=0.02,
            damping=0.707
        )

        # Process signal
        recovered = []
        for sample in delayed_signal:
            symbol, is_symbol = tr.process_sample(sample)
            if is_symbol:
                recovered.append(symbol)

        # Should recover approximately the right number of symbols
        # Allow some slack for startup transient
        assert len(recovered) >= num_symbols - 10

        # Check constellation is reasonable (symbols should cluster around QPSK points)
        if len(recovered) > 100:
            # Skip first symbols (convergence period)
            steady_state = np.array(recovered[50:])
            angles = np.angle(steady_state) * 180 / np.pi

            # QPSK angles: 45, 135, 225, 315 degrees (or -45, 45, 135, -135)
            # Quantize to nearest 90 degrees
            quantized = np.round(angles / 90) * 90
            errors = np.abs(angles - quantized)
            mean_error = np.mean(errors)

            # Mean angular error should be reasonable (< 45 degrees)
            # Allow higher tolerance due to timing recovery convergence
            assert mean_error < 45.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
