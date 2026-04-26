"""Carrier Recovery using Costas loop.

This module implements carrier frequency and phase synchronization
for coherent demodulation of DVB-S2 signals.

Key concepts:
- Costas loop is a phase-locked loop (PLL) that tracks carrier phase
- For QPSK, the phase detector uses the 4th power to remove modulation
- Frequency offset is tracked by the loop integrator
"""

import numpy as np
from typing import Optional

from dvb_ng.core.types import ModulationType


def estimate_frequency_offset(
    signal: np.ndarray,
    sample_rate: float,
    method: str = 'fft'
) -> float:
    """Estimate frequency offset in a signal.

    Uses the 4th power method for QPSK-like signals, which removes
    the modulation and leaves a tone at 4x the frequency offset.

    Args:
        signal: Complex baseband signal
        sample_rate: Sample rate in Hz
        method: Estimation method ('fft' or 'delay_product')

    Returns:
        Estimated frequency offset in Hz
    """
    if method == 'fft':
        return _estimate_fft(signal, sample_rate)
    else:
        return _estimate_delay_product(signal, sample_rate)


def _estimate_fft(signal: np.ndarray, sample_rate: float) -> float:
    """Estimate frequency using FFT of 4th power."""
    # Remove DC
    signal = signal - np.mean(signal)

    # 4th power to remove QPSK modulation
    # For QPSK: s^4 removes the 4-phase rotation, leaving carrier at 4*f_offset
    power4 = signal ** 4

    # Compute FFT
    n = len(power4)
    fft_result = np.fft.fft(power4)
    freqs = np.fft.fftfreq(n, 1.0/sample_rate)

    # Find peak
    peak_idx = np.argmax(np.abs(fft_result))
    peak_freq = freqs[peak_idx]

    # Divide by 4 to get actual frequency offset
    freq_offset = peak_freq / 4.0

    return float(freq_offset)


def _estimate_delay_product(signal: np.ndarray, sample_rate: float) -> float:
    """Estimate frequency using delay-and-multiply method."""
    # Use delay of 1 sample
    delay = 1
    if len(signal) <= delay:
        return 0.0

    # Complex conjugate product
    product = signal[delay:] * np.conj(signal[:-delay])

    # Average phase
    avg_phase = np.angle(np.mean(product))

    # Convert to frequency
    freq_offset = avg_phase * sample_rate / (2 * np.pi * delay)

    return float(freq_offset)


def correct_frequency_offset(
    signal: np.ndarray,
    sample_rate: float,
    freq_offset: float,
) -> np.ndarray:
    """Correct frequency offset in a signal.

    Args:
        signal: Complex baseband signal with frequency offset
        sample_rate: Sample rate in Hz
        freq_offset: Frequency offset to correct (Hz)

    Returns:
        Frequency-corrected signal
    """
    # Generate correction signal
    t = np.arange(len(signal)) / sample_rate
    correction = np.exp(-1j * 2 * np.pi * freq_offset * t)

    # Apply correction
    corrected = signal * correction

    return corrected.astype(np.complex64)


class CostasLoop:
    """Costas loop for carrier phase and frequency recovery.

    Implements a second-order PLL-based carrier recovery loop suitable
    for QPSK modulation. The phase detector uses a decision-directed
    approach or the 4th power method.

    Attributes:
        modulation: Modulation type
        sample_rate: Sample rate in Hz
        loop_bandwidth: Normalized loop bandwidth
        damping: Loop damping factor
        phase_error: Current phase error estimate
        frequency_offset: Current frequency offset estimate
    """

    def __init__(
        self,
        modulation: ModulationType = ModulationType.QPSK,
        sample_rate: float = 1.0,
        loop_bandwidth: float = 0.01,
        damping: float = 0.707,
    ):
        """Initialize Costas loop.

        Args:
            modulation: Modulation type (QPSK, 8PSK, etc.)
            sample_rate: Sample rate in Hz
            loop_bandwidth: Loop bandwidth (normalized to sample rate)
            damping: Loop damping factor (default 0.707 for critical damping)
        """
        self.modulation = modulation
        self.sample_rate = sample_rate
        self.loop_bandwidth = loop_bandwidth
        self.damping = damping

        # Calculate loop filter coefficients
        # For a second-order PLL:
        # theta = loop_bandwidth / (damping + 1/(4*damping))
        # Kp = 2 * theta
        # Ki = theta^2
        theta = loop_bandwidth / (damping + 1.0 / (4.0 * damping))
        self.kp = 2.0 * theta
        self.ki = theta ** 2

        # State variables
        self.phase_error = 0.0
        self.frequency_offset = 0.0
        self.integral = 0.0
        self.nco_phase = 0.0  # Numerically Controlled Oscillator phase

        # Sample count for statistics
        self.sample_count = 0
        self.lock_count = 0

        # Lock detection
        self._phase_error_history = []
        self._history_size = 100
        self._is_locked = False

    def _phase_detector(self, sample: complex) -> float:
        """QPSK phase detector using decision-directed method.

        For QPSK, the phase error is computed as:
            e = Im(d* · s)
        where d is the decision (hard limiter output) and s is the sample.

        This is equivalent to measuring the rotation between the received
        symbol and the nearest constellation point.

        Args:
            sample: Received complex sample

        Returns:
            Phase error in radians
        """
        # Decision: quantize to nearest QPSK point
        # QPSK points are at 45, 135, 225, 315 degrees
        # Decision is made independently on I and Q
        i_decision = 1.0 if sample.real > 0 else -1.0
        q_decision = 1.0 if sample.imag > 0 else -1.0
        decision = complex(i_decision, q_decision)

        # Phase error: cross product (imaginary part of conj(decision) * sample)
        # This gives the sine of the phase difference
        error_complex = np.conj(decision) * sample
        phase_error = np.arctan2(error_complex.imag, error_complex.real)

        return phase_error

    def _phase_detector_4th_power(self, sample: complex) -> float:
        """Alternative phase detector using 4th power method.

        This method raises the sample to the 4th power to remove
        QPSK modulation, then extracts the phase.

        Args:
            sample: Received complex sample

        Returns:
            Phase error in radians
        """
        # 4th power removes 4-phase modulation
        power4 = sample ** 4

        if abs(power4) < 1e-10:
            return 0.0

        # Phase of 4th power is 4 times the phase error (modulo 2π)
        phase_4x = np.angle(power4)

        # Divide by 4 to get phase error
        # Need to handle quadrant ambiguity
        phase_error = phase_4x / 4.0

        return phase_error

    def _update_nco(self, phase_adjustment: float):
        """Update Numerically Controlled Oscillator.

        Args:
            phase_adjustment: Phase adjustment from loop filter
        """
        # Update NCO phase
        self.nco_phase += phase_adjustment

        # Wrap to [-π, π]
        self.nco_phase = np.arctan2(np.sin(self.nco_phase), np.cos(self.nco_phase))

    def _check_lock(self, phase_error: float):
        """Check if loop is locked.

        Lock is declared when phase error variance is low.

        Args:
            phase_error: Current phase error
        """
        self._phase_error_history.append(abs(phase_error))

        if len(self._phase_error_history) > self._history_size:
            self._phase_error_history.pop(0)

        if len(self._phase_error_history) >= 50:
            variance = np.var(self._phase_error_history)
            # Lock if variance is small
            self._is_locked = variance < 0.1  # threshold

    def process_sample(self, sample: complex) -> complex:
        """Process a single sample through the Costas loop.

        Args:
            sample: Input sample with phase/frequency offset

        Returns:
            Phase-corrected sample
        """
        self.sample_count += 1

        # Generate local oscillator signal
        lo = np.exp(-1j * self.nco_phase)

        # Mix input with LO (phase derotation)
        derotated = sample * lo

        # Phase detection
        phase_error = self._phase_detector(derotated)
        self.phase_error = phase_error

        # Loop filter (PI controller)
        self.integral += self.ki * phase_error

        # Limit integral to prevent windup
        max_integral = np.pi  # Limit to +/- π
        self.integral = np.clip(self.integral, -max_integral, max_integral)

        # Total correction
        phase_correction = self.kp * phase_error + self.integral

        # Update NCO
        self._update_nco(phase_correction)

        # Update frequency estimate
        self.frequency_offset = self.integral * self.sample_rate / (2 * np.pi)

        # Check lock
        self._check_lock(phase_error)

        if self._is_locked:
            self.lock_count += 1

        return derotated

    def process_block(self, samples: np.ndarray) -> np.ndarray:
        """Process a block of samples.

        Args:
            samples: Input samples array

        Returns:
            Phase-corrected samples
        """
        outputs = []
        for sample in samples:
            output = self.process_sample(sample)
            outputs.append(output)
        return np.array(outputs, dtype=np.complex64)

    def reset(self):
        """Reset Costas loop state."""
        self.phase_error = 0.0
        self.frequency_offset = 0.0
        self.integral = 0.0
        self.nco_phase = 0.0
        self.sample_count = 0
        self.lock_count = 0
        self._phase_error_history = []
        self._is_locked = False

    def is_locked(self) -> bool:
        """Check if loop is locked.

        Returns:
            True if carrier lock is achieved
        """
        return self._is_locked

    def get_status(self) -> dict:
        """Get Costas loop status.

        Returns:
            Dictionary with status information
        """
        return {
            'modulation': self.modulation.value,
            'sample_rate': self.sample_rate,
            'loop_bandwidth': self.loop_bandwidth,
            'damping': self.damping,
            'phase_error': float(self.phase_error),
            'phase_error_deg': float(np.degrees(self.phase_error)),
            'frequency_offset': float(self.frequency_offset),
            'nco_phase': float(self.nco_phase),
            'nco_phase_deg': float(np.degrees(self.nco_phase)),
            'is_locked': self._is_locked,
            'sample_count': self.sample_count,
            'lock_count': self.lock_count,
            'kp': self.kp,
            'ki': self.ki,
            'integral': float(self.integral),
        }
