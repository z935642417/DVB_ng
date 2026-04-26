"""Timing Recovery using Gardner algorithm.

This module implements symbol timing synchronization for DVB-S2 receivers.
The Gardner algorithm is used for timing error detection, which works well
for BPSK, QPSK, and higher-order PSK/QAM modulations.

Key concepts:
- Timing recovery synchronizes receiver sampling clock to transmitter symbol clock
- Gardner algorithm detects timing error using samples at symbol rate and midpoints
- Interpolation is used for fractional timing adjustment
"""

import numpy as np
from typing import Tuple, Optional, List
from scipy import interpolate


class Interpolator:
    """Interpolator for fractional timing adjustment.

    Supports linear and cubic interpolation methods for resampling
    signals at fractional intervals.
    """

    def __init__(self, method: str = 'linear'):
        """Initialize interpolator.

        Args:
            method: Interpolation method ('linear' or 'cubic')
        """
        if method not in ['linear', 'cubic']:
            raise ValueError(f"Unknown interpolation method: {method}")
        self.method = method

    def interpolate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_new: float
    ) -> complex:
        """Interpolate at a new x position.

        Args:
            x: Original sample positions (1D array)
            y: Sample values (can be complex)
            x_new: New position to interpolate at

        Returns:
            Interpolated value at x_new
        """
        if self.method == 'linear':
            return self._linear_interpolate(x, y, x_new)
        else:  # cubic
            return self._cubic_interpolate(x, y, x_new)

    def _linear_interpolate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_new: float
    ) -> complex:
        """Linear interpolation."""
        # Find surrounding points
        if x_new <= x[0]:
            return y[0]
        if x_new >= x[-1]:
            return y[-1]

        # Find index of point just below x_new
        idx = np.searchsorted(x, x_new) - 1
        idx = max(0, min(idx, len(x) - 2))

        # Linear interpolation
        x0, x1 = x[idx], x[idx + 1]
        y0, y1 = y[idx], y[idx + 1]

        if x1 == x0:
            return y0

        t = (x_new - x0) / (x1 - x0)
        return y0 + t * (y1 - y0)

    def _cubic_interpolate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_new: float
    ) -> complex:
        """Cubic interpolation using cubic splines."""
        # Handle boundaries
        if x_new <= x[0]:
            return y[0]
        if x_new >= x[-1]:
            return y[-1]

        # Use scipy's CubicSpline for real and imaginary parts separately
        if np.iscomplexobj(y):
            cs_real = interpolate.CubicSpline(x, y.real)
            cs_imag = interpolate.CubicSpline(x, y.imag)
            return cs_real(x_new) + 1j * cs_imag(x_new)
        else:
            cs = interpolate.CubicSpline(x, y)
            return cs(x_new)


def calculate_timing_error(
    y_mid: complex,
    y_early: complex,
    y_late: complex
) -> complex:
    """Calculate Gardner timing error.

    The Gardner timing error detector computes:
        e = y[n-1/2] * (y[n] - y[n-1])

    Where:
        y[n-1/2]: Sample at midpoint between symbols (fractional)
        y[n-1]: Previous symbol sample (early)
        y[n]: Current symbol sample (late)

    For complex signals, we compute separate I and Q timing errors:
        e_i = Re(y_mid) * (Re(y_late) - Re(y_early))
        e_q = Im(y_mid) * (Im(y_late) - Im(y_early))
        e = e_i + j*e_q

    Args:
        y_mid: Midpoint sample (fractional position)
        y_early: Previous symbol sample
        y_late: Current symbol sample

    Returns:
        Timing error estimate (complex, with I and Q contributions)
    """
    # Compute separate I and Q timing errors
    e_i = y_mid.real * (y_late.real - y_early.real)
    e_q = y_mid.imag * (y_late.imag - y_early.imag)
    return complex(e_i, e_q)


class GardnerTimingRecovery:
    """Gardner timing recovery loop for symbol synchronization.

    This implements a second-order PLL-based timing recovery loop using
    the Gardner timing error detector.

    Attributes:
        sps: Samples per symbol
        loop_bandwidth: Loop bandwidth (normalized to symbol rate)
        damping: Damping factor (default 0.707 for critical damping)
        timing_offset: Current timing offset estimate
    """

    def __init__(
        self,
        sps: int,
        loop_bandwidth: float = 0.01,
        damping: float = 0.707,
        max_offset: float = 0.5,
    ):
        """Initialize Gardner timing recovery.

        Args:
            sps: Samples per symbol
            loop_bandwidth: Loop bandwidth (0.001 to 0.1 typical)
            damping: Loop damping factor (0.707 typical)
            max_offset: Maximum allowed timing offset
        """
        self.sps = sps
        self.loop_bandwidth = loop_bandwidth
        self.damping = damping
        self.max_offset = max_offset

        # Calculate loop filter coefficients (Proportional-Integral)
        # For a second-order PLL:
        # Kp = 4 * damping * bandwidth / (damping + 1/(4*damping))
        # Ki = 4 * bandwidth^2 / (damping + 1/(4*damping))^2
        denom = damping + 1.0 / (4.0 * damping)
        self.kp = 4.0 * damping * loop_bandwidth / denom
        self.ki = 4.0 * loop_bandwidth ** 2 / (denom ** 2)

        # State variables
        self.timing_offset = 0.0
        self.integral = 0.0
        self.sample_count = 0
        self.symbol_count = 0

        # Sample buffer for interpolation
        self._buffer: List[complex] = []
        self._buffer_size = 4  # Need at least 4 samples for cubic interpolation

        # Previous samples for Gardner detector
        self._prev_late: Optional[complex] = None
        self._prev_mid: Optional[complex] = None

        # Counter for symbol timing
        self._frac_counter = 0.0

    def process_sample(self, sample: complex) -> Tuple[complex, bool]:
        """Process a single sample.

        Args:
            sample: Input sample

        Returns:
            Tuple of (output_symbol, is_symbol_time)
            is_symbol_time is True when a symbol decision is made
        """
        self.sample_count += 1

        # Add to buffer
        self._buffer.append(sample)
        if len(self._buffer) > self._buffer_size:
            self._buffer.pop(0)

        # Initialize on first call
        if self._prev_late is None:
            self._prev_late = sample
            return sample, False

        # Increment fractional counter
        self._frac_counter += 1.0

        # Check if it's time for a symbol decision
        symbol_time = self._frac_counter >= (self.sps + self.timing_offset)

        if not symbol_time:
            # Store as potential midpoint sample
            # Midpoint is roughly at sps/2
            if abs(self._frac_counter - self.sps / 2) < 0.5:
                self._prev_mid = sample
            return sample, False

        # Symbol timing reached - make decision and update loop
        self._frac_counter -= (self.sps + self.timing_offset)
        self.symbol_count += 1

        # Current sample is the "late" sample (current symbol)
        y_late = sample

        # Get midpoint sample (interpolate if needed)
        if self._prev_mid is None and len(self._buffer) >= 2:
            # Estimate midpoint by interpolation
            y_mid = (self._buffer[-2] + self._buffer[-1]) / 2
        else:
            y_mid = self._prev_mid if self._prev_mid is not None else y_late

        # Get early sample (previous symbol)
        y_early = self._prev_late

        # Calculate timing error using Gardner algorithm
        if y_early is not None:
            timing_error = calculate_timing_error(y_mid, y_early, y_late)

            # Use real part of error (phase-insensitive)
            error_real = timing_error.real

            # Update loop filter (PI controller)
            self.integral += self.ki * error_real
            self.integral = np.clip(self.integral, -self.max_offset, self.max_offset)

            timing_correction = self.kp * error_real + self.integral
            self.timing_offset = np.clip(
                timing_correction,
                -self.max_offset,
                self.max_offset
            )

        # Update previous samples
        self._prev_late = y_late
        self._prev_mid = None  # Reset for next symbol

        # Return interpolated symbol value
        # For simplicity, return the late sample
        # In a full implementation, we'd interpolate to exact timing
        symbol_value = y_late

        return symbol_value, True

    def process_block(self, samples: np.ndarray) -> np.ndarray:
        """Process a block of samples.

        Args:
            samples: Input samples array

        Returns:
            Recovered symbols array
        """
        symbols = []
        for sample in samples:
            symbol, is_symbol = self.process_sample(sample)
            if is_symbol:
                symbols.append(symbol)
        return np.array(symbols, dtype=np.complex64)

    def reset(self):
        """Reset timing recovery state."""
        self.timing_offset = 0.0
        self.integral = 0.0
        self.sample_count = 0
        self.symbol_count = 0
        self._buffer = []
        self._prev_late = None
        self._prev_mid = None
        self._frac_counter = 0.0

    def get_status(self) -> dict:
        """Get timing recovery status.

        Returns:
            Dictionary with status information
        """
        return {
            'sps': self.sps,
            'timing_offset': float(self.timing_offset),
            'loop_bandwidth': self.loop_bandwidth,
            'damping': self.damping,
            'sample_count': self.sample_count,
            'symbol_count': self.symbol_count,
            'kp': self.kp,
            'ki': self.ki,
            'integral': float(self.integral),
        }
