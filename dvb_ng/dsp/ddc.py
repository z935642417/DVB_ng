"""Digital Down Converter for IF and complex baseband signals.

Converts signals from IF to baseband and handles sample rate conversion.
Compatible with Python 3.8+.
"""

import numpy as np
from scipy import signal
from typing import Optional


class DigitalDownConverter:
    """Digital Down Converter for DVB signals.
    
    Handles:
    - Frequency shifting (mixing)
    - Lowpass filtering
    - Sample rate conversion
    - IF to baseband conversion
    """
    
    def __init__(self, sample_rate: float):
        """Initialize DDC.
        
        Args:
            sample_rate: Input sample rate in Hz
        """
        self.sample_rate = sample_rate
        self._nyquist = sample_rate / 2
    
    def frequency_shift(
        self, 
        data: np.ndarray, 
        frequency: float
    ) -> np.ndarray:
        """Shift signal frequency.
        
        Args:
            data: Complex input signal
            frequency: Frequency shift in Hz (positive = up, negative = down)
            
        Returns:
            Frequency-shifted complex signal
        """
        t = np.arange(len(data)) / self.sample_rate
        shift_factor = np.exp(-1j * 2 * np.pi * frequency * t)
        return (data * shift_factor).astype(np.complex64)
    
    def lowpass_filter(
        self,
        data: np.ndarray,
        cutoff_freq: float,
        order: int = 5,
    ) -> np.ndarray:
        """Apply Butterworth lowpass filter.
        
        Args:
            data: Input signal (real or complex)
            cutoff_freq: Cutoff frequency in Hz
            order: Filter order
            
        Returns:
            Filtered signal
        """
        # Normalize cutoff to Nyquist
        normalized_cutoff = cutoff_freq / self._nyquist
        
        # Design filter
        b, a = signal.butter(order, normalized_cutoff, btype='low')
        
        # Apply filter
        if np.iscomplexobj(data):
            # Filter real and imaginary separately
            real_filtered = signal.filtfilt(b, a, data.real)
            imag_filtered = signal.filtfilt(b, a, data.imag)
            return (real_filtered + 1j * imag_filtered).astype(np.complex64)
        else:
            return signal.filtfilt(b, a, data).astype(np.float32)
    
    def resample(
        self,
        data: np.ndarray,
        output_rate: float,
    ) -> np.ndarray:
        """Resample signal to new rate.
        
        Uses scipy.signal.resample_poly for rational resampling.
        
        Args:
            data: Input signal
            output_rate: Desired output sample rate
            
        Returns:
            Resampled signal
        """
        # Calculate resampling ratio
        ratio = output_rate / self.sample_rate
        
        # Use resample_poly for better performance
        # Find integer up/down factors
        from fractions import Fraction
        frac = Fraction(ratio).limit_denominator(1000)
        
        if np.iscomplexobj(data):
            real_resampled = signal.resample_poly(
                data.real, frac.numerator, frac.denominator
            )
            imag_resampled = signal.resample_poly(
                data.imag, frac.numerator, frac.denominator
            )
            return (real_resampled + 1j * imag_resampled).astype(np.complex64)
        else:
            return signal.resample_poly(
                data, frac.numerator, frac.denominator
            ).astype(np.float32)
    
    def process_if_signal(
        self,
        if_signal: np.ndarray,
        if_frequency: float,
        output_rate: Optional[float] = None,
        bandwidth: Optional[float] = None,
    ) -> np.ndarray:
        """Process IF real signal to complex baseband.
        
        Steps:
        1. Create analytic signal (Hilbert transform)
        2. Shift to baseband
        3. Lowpass filter
        4. Resample (optional)
        
        Args:
            if_signal: Real IF signal
            if_frequency: IF center frequency in Hz
            output_rate: Optional output sample rate
            bandwidth: Signal bandwidth for filtering
            
        Returns:
            Complex baseband signal
        """
        # Create analytic signal
        analytic = signal.hilbert(if_signal)
        
        # Shift to baseband
        baseband = self.frequency_shift(analytic, if_frequency)
        
        # Lowpass filter
        if bandwidth is not None:
            baseband = self.lowpass_filter(baseband, bandwidth / 2)
        
        # Resample if needed
        if output_rate is not None and output_rate != self.sample_rate:
            baseband = self.resample(baseband, output_rate)
            self.sample_rate = output_rate
            self._nyquist = output_rate / 2
        
        return baseband.astype(np.complex64)
    
    def process_complex(
        self,
        signal: np.ndarray,
        frequency_offset: float = 0.0,
        output_rate: Optional[float] = None,
        bandwidth: Optional[float] = None,
    ) -> np.ndarray:
        """Process complex baseband signal.
        
        Args:
            signal: Complex baseband signal
            frequency_offset: Frequency correction to apply
            output_rate: Optional output sample rate
            bandwidth: Signal bandwidth for filtering
            
        Returns:
            Processed complex signal
        """
        # Apply frequency correction
        if frequency_offset != 0:
            signal = self.frequency_shift(signal, frequency_offset)
        
        # Lowpass filter
        if bandwidth is not None:
            signal = self.lowpass_filter(signal, bandwidth / 2)
        
        # Resample if needed
        if output_rate is not None and output_rate != self.sample_rate:
            signal = self.resample(signal, output_rate)
            self.sample_rate = output_rate
            self._nyquist = output_rate / 2
        
        return signal.astype(np.complex64)
