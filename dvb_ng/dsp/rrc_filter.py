"""Root Raised Cosine (RRC) Filter for pulse shaping and matched filtering.

DVB-S2 uses RRC filtering with configurable roll-off factors (0.20, 0.25, 0.35).
"""

import numpy as np
from typing import Union
from scipy import signal

from dvb_ng.core.types import RollOff


def design_rrc_filter(
    sample_rate: float,
    symbol_rate: float,
    rolloff: Union[float, RollOff],
    span: int = 8,
) -> np.ndarray:
    """Design a Root Raised Cosine filter.

    The RRC filter is used for pulse shaping in DVB-S2. The impulse response
    satisfies the Nyquist criterion when combined with its matched filter.

    Formula:
        h(t) = [sin(πt(1-α)/T) + 4α(t/T)cos(πt(1+α)/T)] / [πt(1-(4αt/T)²)/T]

    Where:
        T = symbol period (1/symbol_rate)
        α = roll-off factor
        t = time samples

    Args:
        sample_rate: Sample rate in Hz
        symbol_rate: Symbol rate in symbols/second
        rolloff: Roll-off factor (0.0 to 1.0) or RollOff enum
        span: Filter span in number of symbols

    Returns:
        Filter coefficients (taps) as float64 array

    Raises:
        ValueError: If parameters are invalid
    """
    # Validate inputs
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if symbol_rate <= 0:
        raise ValueError(f"symbol_rate must be positive, got {symbol_rate}")
    if sample_rate < symbol_rate:
        raise ValueError(f"sample_rate must be >= symbol_rate")

    # Extract roll-off value from enum if needed
    if isinstance(rolloff, RollOff):
        alpha = rolloff.value
    else:
        alpha = float(rolloff)

    if not 0 <= alpha <= 1:
        raise ValueError(f"rolloff must be between 0 and 1, got {alpha}")

    # Calculate filter parameters
    T = 1.0 / symbol_rate  # Symbol period
    sps = int(sample_rate / symbol_rate)  # Samples per symbol

    # Time vector: from -span*T/2 to +span*T/2
    # Length = span * sps + 1 (odd length for symmetry)
    num_taps = span * sps + 1
    t = np.arange(num_taps) - (num_taps - 1) // 2
    t = t / sps  # Normalize to symbol intervals

    # Calculate RRC impulse response
    # Handle special cases where denominator approaches zero
    taps = np.zeros(num_taps, dtype=np.float64)

    for i, ti in enumerate(t):
        if ti == 0:
            # Limit as t->0: h(0) = 1 - α + 4α/π
            # For normalized filter (unit energy), we use a different normalization
            taps[i] = 1.0 - alpha + 4 * alpha / np.pi
        elif alpha == 0:
            # Pure sinc filter (raised cosine with α=0)
            # h(t) = sin(πt/T) / (πt/T)
            pi_t_over_T = np.pi * ti
            taps[i] = np.sin(pi_t_over_T) / pi_t_over_T
        elif abs(abs(ti) - 1 / (4 * alpha)) < 1e-10:
            # Limit at t = ±T/(4α): use L'Hôpital's rule
            # h(T/(4α)) = α/√2 * [(1+2/π)sin(π/(4α)) + (1-2/π)cos(π/(4α))]
            x = np.pi / (4 * alpha)
            taps[i] = (alpha / np.sqrt(2)) * (
                (1 + 2/np.pi) * np.sin(x) +
                (1 - 2/np.pi) * np.cos(x)
            )
        else:
            # General case
            t_over_T = ti
            pi_t_over_T = np.pi * t_over_T

            numerator = (
                np.sin(pi_t_over_T * (1 - alpha)) +
                4 * alpha * t_over_T * np.cos(pi_t_over_T * (1 + alpha))
            )
            denominator = (
                np.pi * t_over_T *
                (1 - (4 * alpha * t_over_T) ** 2)
            )

            taps[i] = numerator / denominator

    # Normalize to unit energy (for matched filter property)
    energy = np.sum(taps ** 2)
    if energy > 0:
        taps = taps / np.sqrt(energy)

    return taps


class RRCFilter:
    """Root Raised Cosine filter for pulse shaping and matched filtering.

    This class provides both pulse shaping (upsampling + filtering) and
    matched filtering for DVB-S2 signals.

    Attributes:
        sample_rate: Sample rate in Hz
        symbol_rate: Symbol rate in symbols/second
        rolloff: Roll-off factor (0.0 to 1.0)
        span: Filter span in symbols
        taps: Filter coefficients
        sps: Samples per symbol
    """

    def __init__(
        self,
        sample_rate: float,
        symbol_rate: float,
        rolloff: Union[float, RollOff],
        span: int = 8,
    ):
        """Initialize RRC filter.

        Args:
            sample_rate: Sample rate in Hz
            symbol_rate: Symbol rate in symbols/second
            rolloff: Roll-off factor or RollOff enum
            span: Filter span in symbols
        """
        self.sample_rate = float(sample_rate)
        self.symbol_rate = float(symbol_rate)
        self.span = int(span)

        # Store roll-off (convert enum to float if needed)
        if isinstance(rolloff, RollOff):
            self.rolloff = rolloff.value
        else:
            self.rolloff = float(rolloff)

        # Calculate samples per symbol
        self.sps = int(self.sample_rate / self.symbol_rate)

        # Design filter
        self.taps = design_rrc_filter(
            sample_rate=self.sample_rate,
            symbol_rate=self.symbol_rate,
            rolloff=self.rolloff,
            span=self.span,
        )

    def pulse_shape(self, symbols: np.ndarray) -> np.ndarray:
        """Apply pulse shaping to symbol sequence.

        Upsamples the symbol sequence and applies the RRC filter.

        Args:
            symbols: Complex symbol sequence

        Returns:
            Upsampled and filtered signal
        """
        # Upsample: insert zeros between symbols
        num_symbols = len(symbols)
        upsampled = np.zeros(num_symbols * self.sps, dtype=np.complex128)
        upsampled[::self.sps] = symbols

        # Apply filter using convolution
        # Use 'same' mode to keep the signal centered
        shaped = signal.convolve(upsampled, self.taps, mode='full')

        # Trim to appropriate length (remove filter delay)
        delay = (len(self.taps) - 1) // 2
        shaped = shaped[delay:delay + len(upsampled)]

        return shaped.astype(np.complex64)

    def matched_filter(self, signal: np.ndarray) -> np.ndarray:
        """Apply matched filtering.

        The matched filter is the time-reversed conjugate of the transmit filter.
        For RRC, this is just the time-reversed filter (since it's real).

        Args:
            signal: Received signal samples

        Returns:
            Filtered signal
        """
        # For RRC, matched filter is the time-reversed filter
        matched_taps = self.taps[::-1]

        # Apply filter using numpy convolve
        filtered = np.convolve(signal, matched_taps, mode='full')

        # Trim to appropriate length (remove filter delay)
        delay = (len(matched_taps) - 1) // 2
        filtered = filtered[delay:delay + len(signal)]

        return filtered.astype(np.complex64)

    def get_filter_info(self) -> dict:
        """Get filter information.

        Returns:
            Dictionary with filter parameters
        """
        return {
            'sample_rate': self.sample_rate,
            'symbol_rate': self.symbol_rate,
            'rolloff': self.rolloff,
            'span': self.span,
            'sps': self.sps,
            'num_taps': len(self.taps),
            'filter_energy': float(np.sum(self.taps ** 2)),
        }
