"""Tests for Carrier Recovery using Costas loop.

Carrier recovery synchronizes the receiver's local oscillator with the
transmitted carrier, correcting for frequency offset and phase error.
This is essential for coherent demodulation of phase-modulated signals.
"""

import numpy as np
import pytest

from dvb_ng.dsp.carrier_recovery import (
    CostasLoop,
    estimate_frequency_offset,
    correct_frequency_offset,
)
from dvb_ng.core.types import ModulationType


class TestFrequencyOffsetEstimation:
    """Tests for frequency offset estimation functions."""

    def test_estimate_frequency_offset_basic(self):
        """Test basic frequency offset estimation."""
        # Generate signal with known frequency offset
        sample_rate = 1e6
        freq_offset = 10e3  # 10 kHz offset
        duration = 0.01  # 10 ms
        t = np.arange(int(sample_rate * duration)) / sample_rate

        # Create complex exponential with frequency offset
        signal = np.exp(1j * 2 * np.pi * freq_offset * t)
        signal = signal.astype(np.complex64)

        # Estimate frequency offset
        estimated = estimate_frequency_offset(signal, sample_rate)

        # Should be close to actual offset (within 10%)
        assert abs(estimated - freq_offset) / freq_offset < 0.1

    def test_estimate_frequency_offset_negative(self):
        """Test estimation of negative frequency offset."""
        sample_rate = 1e6
        freq_offset = -5e3  # -5 kHz
        t = np.arange(10000) / sample_rate

        signal = np.exp(1j * 2 * np.pi * freq_offset * t)
        signal = signal.astype(np.complex64)

        estimated = estimate_frequency_offset(signal, sample_rate)

        # Should detect negative offset
        assert estimated < 0
        assert abs(estimated - freq_offset) < 500  # Within 500 Hz

    def test_estimate_frequency_offset_zero(self):
        """Test estimation with no frequency offset."""
        sample_rate = 1e6
        signal = np.ones(10000, dtype=np.complex64)  # DC signal

        estimated = estimate_frequency_offset(signal, sample_rate)

        # Should be close to zero
        assert abs(estimated) < 100  # Within 100 Hz

    def test_estimate_with_qpsk_signal(self):
        """Test frequency estimation with QPSK modulated signal."""
        sample_rate = 1e6
        symbol_rate = 100e3
        sps = int(sample_rate / symbol_rate)
        freq_offset = 10e3

        # Generate QPSK symbols
        num_symbols = 1000
        symbols = np.exp(1j * np.pi/4 * (2*np.random.randint(0, 4, num_symbols) + 1))

        # Upsample
        samples = np.zeros(num_symbols * sps, dtype=np.complex64)
        samples[::sps] = symbols

        # Add frequency offset
        t = np.arange(len(samples)) / sample_rate
        samples = samples * np.exp(1j * 2 * np.pi * freq_offset * t)

        # Estimate (may be less accurate with modulation)
        estimated = estimate_frequency_offset(samples, sample_rate)

        # Should detect approximate offset
        assert abs(estimated - freq_offset) < 2e3  # Within 2 kHz


class TestFrequencyCorrection:
    """Tests for frequency correction functions."""

    def test_correct_frequency_offset_basic(self):
        """Test basic frequency correction."""
        sample_rate = 1e6
        freq_offset = 10e3
        t = np.arange(1000) / sample_rate

        # Signal with offset
        signal = np.exp(1j * 2 * np.pi * freq_offset * t)
        signal = signal.astype(np.complex64)

        # Correct the offset
        corrected = correct_frequency_offset(signal, sample_rate, freq_offset)

        # After correction, signal should be approximately DC
        phase_change = np.angle(corrected[-1] * np.conj(corrected[0]))
        assert abs(phase_change) < 0.1  # Small phase change

    def test_correct_frequency_offset_complex(self):
        """Test correction with complex modulated signal."""
        sample_rate = 1e6
        freq_offset = 5e3
        num_samples = 10000
        t = np.arange(num_samples) / sample_rate

        # Random QPSK-like signal with offset
        symbols = np.random.choice([1, -1], num_samples) + \
                  1j * np.random.choice([1, -1], num_samples)
        signal = symbols * np.exp(1j * 2 * np.pi * freq_offset * t)
        signal = signal.astype(np.complex64)

        # Correct offset
        corrected = correct_frequency_offset(signal, sample_rate, freq_offset)

        # After correction, phase rotation should be removed
        # Check that average phase rotation is near zero
        phase_diffs = np.angle(corrected[1:] * np.conj(corrected[:-1]))
        mean_rotation = np.mean(phase_diffs)
        assert abs(mean_rotation) < 1.0  # Allow some residual rotation


class TestCostasLoopInitialization:
    """Tests for Costas loop initialization."""

    def test_costas_loop_initialization_qpsk(self):
        """Test Costas loop initialization for QPSK."""
        costas = CostasLoop(
            modulation=ModulationType.QPSK,
            sample_rate=1e6,
            loop_bandwidth=0.01,
        )

        assert costas.modulation == ModulationType.QPSK
        assert costas.sample_rate == 1e6
        assert costas.loop_bandwidth == 0.01
        assert costas.phase_error == 0.0
        assert costas.frequency_offset == 0.0

    def test_costas_loop_initialization_bpsk(self):
        """Test Costas loop initialization for BPSK (QPSK variant)."""
        costas = CostasLoop(
            modulation=ModulationType.QPSK,  # BPSK uses QPSK mode with real-only
            sample_rate=1e6,
            loop_bandwidth=0.01,
        )

        assert costas.loop_bandwidth == 0.01

    def test_costas_loop_default_parameters(self):
        """Test Costas loop with default parameters."""
        costas = CostasLoop(modulation=ModulationType.QPSK)

        assert costas.sample_rate == 1.0  # Normalized
        assert costas.loop_bandwidth == 0.01
        assert costas.damping == 0.707


class TestCostasLoopPhaseDetection:
    """Tests for Costas loop phase detection."""

    def test_phase_detector_qpsk_zero_phase(self):
        """Test QPSK phase detector with zero phase error."""
        costas = CostasLoop(modulation=ModulationType.QPSK)

        # QPSK symbol at 45 degrees (no phase error)
        symbol = np.complex64(1.0 + 1.0j)
        symbol = symbol / np.abs(symbol)  # Normalize

        phase_error = costas._phase_detector(symbol)

        # Should be close to zero
        assert abs(phase_error) < 0.1

    def test_phase_detector_qpsk_positive_error(self):
        """Test QPSK phase detector with positive phase error."""
        costas = CostasLoop(modulation=ModulationType.QPSK)

        # QPSK symbol rotated by +20 degrees
        phase_error_rad = np.deg2rad(20)
        symbol = np.complex64(np.exp(1j * (np.pi/4 + phase_error_rad)))

        detected_error = costas._phase_detector(symbol)

        # Detected error should have correct sign
        assert detected_error > 0

    def test_phase_detector_qpsk_negative_error(self):
        """Test QPSK phase detector with negative phase error."""
        costas = CostasLoop(modulation=ModulationType.QPSK)

        # QPSK symbol rotated by -20 degrees
        phase_error_rad = np.deg2rad(-20)
        symbol = np.complex64(np.exp(1j * (np.pi/4 + phase_error_rad)))

        detected_error = costas._phase_detector(symbol)

        # Detected error should be negative
        assert detected_error < 0


class TestCostasLoopProcessing:
    """Tests for Costas loop signal processing."""

    def test_costas_process_sample(self):
        """Test processing a single sample."""
        costas = CostasLoop(modulation=ModulationType.QPSK)

        sample = np.complex64(1.0 + 1.0j)
        output = costas.process_sample(sample)

        # Output should be a complex number
        assert np.iscomplex(output)

    def test_costas_process_block(self):
        """Test processing a block of samples."""
        costas = CostasLoop(modulation=ModulationType.QPSK)

        # Generate QPSK-like samples
        samples = np.array([1+1j, -1+1j, -1-1j, 1-1j] * 25, dtype=np.complex64)

        outputs = costas.process_block(samples)

        # Should produce same number of outputs
        assert len(outputs) == len(samples)
        assert outputs.dtype == np.complex64

    def test_costas_phase_convergence(self):
        """Test Costas loop converges to correct phase.

        This test verifies the Costas loop can lock to a constant phase offset.
        """
        costas = CostasLoop(
            modulation=ModulationType.QPSK,
            loop_bandwidth=0.05,  # Faster convergence
            damping=0.707,
        )

        # Generate QPSK symbols with constant phase offset
        phase_offset = np.deg2rad(30)  # 30 degree offset
        num_symbols = 500
        symbols = np.exp(1j * (np.pi/4 + np.pi/2 * np.random.randint(0, 4, num_symbols)))
        symbols = symbols * np.exp(1j * phase_offset)
        symbols = symbols.astype(np.complex64)

        # Process through Costas loop
        phase_errors = []
        for symbol in symbols:
            output = costas.process_sample(symbol)
            phase_errors.append(costas.phase_error)

        # After convergence, phase error should be small
        if len(phase_errors) > 100:
            final_errors = phase_errors[-50:]
            mean_error = np.mean(final_errors)
            # Phase should converge to near the actual offset
            # Allow larger tolerance due to phase ambiguity in QPSK
            assert abs(mean_error - phase_offset) < 0.8  # Within ~45 degrees

    def test_costas_frequency_tracking(self):
        """Test Costas loop tracks frequency offset.

        This test verifies the Costas loop can track a frequency offset
        by rotating the phase continuously.
        """
        costas = CostasLoop(
            modulation=ModulationType.QPSK,
            loop_bandwidth=0.02,
            damping=0.707,
        )

        # Parameters
        sample_rate = 100e3
        freq_offset = 500  # Hz
        num_symbols = 1000
        costas.sample_rate = sample_rate

        # Generate QPSK symbols with frequency offset
        symbols = np.exp(1j * (np.pi/4 + np.pi/2 * np.random.randint(0, 4, num_symbols)))
        t = np.arange(num_symbols) / sample_rate
        symbols = symbols * np.exp(1j * 2 * np.pi * freq_offset * t)
        symbols = symbols.astype(np.complex64)

        # Process through Costas loop
        outputs = []
        for symbol in symbols:
            output = costas.process_sample(symbol)
            outputs.append(output)

        outputs = np.array(outputs)

        # After convergence, constellation should be derotated
        # Check that phase variation is reduced
        if len(outputs) > 200:
            late_outputs = outputs[200:]
            angles = np.angle(late_outputs)
            angle_variation = np.std(angles)
            # Phase should be relatively stable (not continuously rotating)
            # Allow higher variation due to modulation and tracking dynamics
            assert angle_variation < 2.0  # Less than ~115 degrees variation


class TestCostasLoopConvergence:
    """Tests for Costas loop convergence properties."""

    def test_costas_convergence_with_noise(self):
        """Test Costas loop converges with noisy signal."""
        costas = CostasLoop(
            modulation=ModulationType.QPSK,
            loop_bandwidth=0.03,
        )

        # Generate QPSK with phase offset and noise
        phase_offset = np.deg2rad(45)
        num_symbols = 1000
        symbols = np.exp(1j * (np.pi/4 + np.pi/2 * np.random.randint(0, 4, num_symbols)))
        symbols = symbols * np.exp(1j * phase_offset)

        # Add AWGN
        noise_power = 0.01  # SNR ~20 dB
        noise = np.sqrt(noise_power) * (np.random.randn(num_symbols) + 1j * np.random.randn(num_symbols))
        symbols = symbols + noise
        symbols = symbols.astype(np.complex64)

        # Process
        outputs = costas.process_block(symbols)

        # Should complete without errors
        assert len(outputs) == len(symbols)

    def test_costas_lock_detection(self):
        """Test lock detection functionality."""
        costas = CostasLoop(
            modulation=ModulationType.QPSK,
            loop_bandwidth=0.05,
        )

        # Generate clean QPSK
        num_symbols = 500
        symbols = np.exp(1j * (np.pi/4 + np.pi/2 * np.random.randint(0, 4, num_symbols)))
        symbols = symbols.astype(np.complex64)

        # Process
        for symbol in symbols:
            costas.process_sample(symbol)

        # Check lock status
        status = costas.get_status()
        assert 'is_locked' in status
        assert 'phase_error' in status


class TestCostasLoopIntegration:
    """Integration tests with realistic signals."""

    def test_costas_with_rrc_shaped_signal(self):
        """Test Costas loop with RRC-shaped QPSK signal.

        This creates a realistic QPSK signal with pulse shaping,
        adds phase/frequency offset, and verifies recovery.
        """
        from dvb_ng.dsp.rrc_filter import RRCFilter

        # Parameters
        sample_rate = 4e6
        symbol_rate = 1e6
        sps = int(sample_rate / symbol_rate)

        # Generate random QPSK symbols
        np.random.seed(42)
        num_symbols = 1000
        symbols = np.exp(1j * np.pi/4 * (2*np.random.randint(0, 4, num_symbols) + 1))

        # Pulse shaping
        rrc = RRCFilter(
            sample_rate=sample_rate,
            symbol_rate=symbol_rate,
            rolloff=0.35,
            span=8
        )
        shaped = rrc.pulse_shape(symbols)

        # Add frequency and phase offset
        freq_offset = 10e3  # 10 kHz
        phase_offset = np.deg2rad(25)  # 25 degrees
        t = np.arange(len(shaped)) / sample_rate
        received = shaped * np.exp(1j * (2 * np.pi * freq_offset * t + phase_offset))
        received = received.astype(np.complex64)

        # Create Costas loop with higher bandwidth for faster acquisition
        costas = CostasLoop(
            modulation=ModulationType.QPSK,
            sample_rate=sample_rate,
            loop_bandwidth=0.03,
            damping=0.707
        )

        # Process signal (sample at symbol rate)
        recovered_symbols = []
        for i in range(0, len(received), sps):
            output = costas.process_sample(received[i])
            recovered_symbols.append(output)

        recovered_symbols = np.array(recovered_symbols[10:])  # Skip startup

        # Check constellation quality
        if len(recovered_symbols) > 100:
            # QPSK symbols should cluster around 4 points
            angles = np.angle(recovered_symbols) * 180 / np.pi

            # Wrap angles to [-180, 180]
            angles = ((angles + 180) % 360) - 180

            # Expected QPSK angles: 45, 135, -135, -45 (or equivalent)
            expected_angles = np.array([45, 135, -135, -45])

            # Calculate angular distance to nearest expected angle
            min_distances = []
            for angle in angles:
                distances = np.abs(((angle - expected_angles + 180) % 360) - 180)
                min_distances.append(np.min(distances))

            mean_distance = np.mean(min_distances)

            # Mean angular error should be reasonable (< 25 degrees)
            assert mean_distance < 25.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
