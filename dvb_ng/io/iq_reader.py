"""IQ data file readers supporting multiple formats.

Supports:
- 16-bit interleaved IQ (I0, Q0, I1, Q1, ...)
- 16-bit real IF signal (converted to complex baseband)
"""

import numpy as np
import os
from typing import Tuple, Optional
from enum import Enum


class InvalidDataError(ValueError):
    """Raised when data format is invalid."""
    pass


class DataFormat(Enum):
    """Supported data formats."""
    INT16_IQ = "int16_iq"  # Interleaved I/Q samples
    INT16_REAL = "int16_real"  # Real IF samples


class IQReader:
    """Reader for IQ and IF signal data files.
    
    Supports automatic format detection based on file extension
    and content analysis.
    """
    
    def __init__(self):
        self._max_int16 = 32767.0
    
    def read_int16_iq(
        self, 
        filepath: str, 
        normalize: bool = True
    ) -> np.ndarray:
        """Read 16-bit interleaved IQ data.
        
        File format: int16[I0], int16[Q0], int16[I1], int16[Q1], ...
        
        Args:
            filepath: Path to binary file
            normalize: If True, scale by 1/32767 to normalize to [-1, 1]
            
        Returns:
            Complex64 array of shape (N,) where N is number of IQ samples
            
        Raises:
            InvalidDataError: If file is empty or has odd number of samples
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Read raw data
        raw = np.fromfile(filepath, dtype=np.int16)
        
        if len(raw) == 0:
            raise InvalidDataError(f"File is empty: {filepath}")
        
        if len(raw) % 2 != 0:
            raise InvalidDataError(
                f"Odd number of samples ({len(raw)}). "
                f"IQ data must have even number of int16 values."
            )
        
        # Convert interleaved to complex
        # I samples are at even indices, Q at odd
        i_data = raw[0::2].astype(np.float32)
        q_data = raw[1::2].astype(np.float32)
        
        if normalize:
            i_data = i_data / self._max_int16
            q_data = q_data / self._max_int16
        
        complex_data = i_data + 1j * q_data
        
        return complex_data.astype(np.complex64)
    
    def read_int16_real(self, filepath: str) -> np.ndarray:
        """Read 16-bit real IF signal data.
        
        Args:
            filepath: Path to binary file
            
        Returns:
            Float32 array of real samples (normalized to [-1, 1])
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        raw = np.fromfile(filepath, dtype=np.int16)
        
        if len(raw) == 0:
            raise InvalidDataError(f"File is empty: {filepath}")
        
        return raw.astype(np.float32) / self._max_int16
    
    def read_int16_real_to_complex(
        self,
        filepath: str,
        sample_rate: float,
        if_frequency: float,
        bandwidth: Optional[float] = None,
    ) -> np.ndarray:
        """Read 16-bit real IF and convert to complex baseband.
        
        Uses Hilbert transform to create analytic signal, then
        frequency shifts to baseband.
        
        Args:
            filepath: Path to binary file
            sample_rate: Sample rate in Hz
            if_frequency: IF center frequency in Hz
            bandwidth: Optional signal bandwidth for filtering
            
        Returns:
            Complex64 array of baseband IQ samples
        """
        from scipy import signal
        
        # Read real IF signal
        real_if = self.read_int16_real(filepath)
        
        # Create analytic signal using Hilbert transform
        # This gives us the positive frequency components only
        analytic_signal = signal.hilbert(real_if)
        
        # Frequency shift to baseband
        # Multiply by exp(-j*2*pi*fc*t) to shift down
        t = np.arange(len(analytic_signal)) / sample_rate
        complex_baseband = analytic_signal * np.exp(
            -1j * 2 * np.pi * if_frequency * t
        )
        
        # Optional: Apply lowpass filter to remove images
        if bandwidth is not None:
            # Design lowpass filter
            nyquist = sample_rate / 2
            cutoff = bandwidth / 2 / nyquist
            b, a = signal.butter(5, cutoff, btype='low')
            # Apply filter to real and imag separately
            complex_baseband = signal.filtfilt(
                b, a, complex_baseband.real
            ) + 1j * signal.filtfilt(
                b, a, complex_baseband.imag
            )
        
        return complex_baseband.astype(np.complex64)
    
    def read_auto(self, filepath: str) -> Tuple[np.ndarray, str]:
        """Automatically detect and read file format.
        
        Detection order:
        1. Check file extension (.iq -> IQ, .real -> real)
        2. Check file size patterns
        3. Try IQ first, fallback to real
        
        Args:
            filepath: Path to binary file
            
        Returns:
            Tuple of (data_array, format_string)
        """
        ext = os.path.splitext(filepath)[1].lower()
        
        # Try extension-based detection first
        if ext in ['.iq', '.ciq']:
            return self.read_int16_iq(filepath), DataFormat.INT16_IQ.value
        elif ext in ['.real', '.if', '.bin']:
            return (
                self.read_int16_real(filepath), 
                DataFormat.INT16_REAL.value
            )
        
        # Size-based heuristics
        file_size = os.path.getsize(filepath)
        
        # If divisible by 4 (2 int16 per complex), likely IQ
        if file_size % 4 == 0 and file_size % 2 == 0:
            try:
                data = self.read_int16_iq(filepath)
                return data, DataFormat.INT16_IQ.value
            except InvalidDataError:
                pass
        
        # Default to real
        data = self.read_int16_real(filepath)
        return data, DataFormat.INT16_REAL.value
    
    def get_file_info(self, filepath: str) -> dict:
        """Get information about data file.
        
        Args:
            filepath: Path to file
            
        Returns:
            Dictionary with file metadata
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        file_size = os.path.getsize(filepath)
        
        info = {
            'filepath': filepath,
            'size_bytes': file_size,
            'size_samples_16bit': file_size // 2,
        }
        
        # Try to detect format
        try:
            _, format_type = self.read_auto(filepath)
            info['detected_format'] = format_type
            
            if format_type == DataFormat.INT16_IQ.value:
                info['iq_samples'] = file_size // 4
            else:
                info['real_samples'] = file_size // 2
        except Exception as e:
            info['detection_error'] = str(e)
        
        return info
