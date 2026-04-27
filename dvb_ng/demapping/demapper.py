"""DVB-S2 symbol demapper.

Supports hard and soft decision demapping for QPSK and 8PSK.
"""

import numpy as np
from typing import Union

from dvb_ng.core.types import ModulationType, BitLLR


class DemapperError(ValueError):
    """Raised when demapping operation fails."""
    pass


class Demapper:
    """Symbol demapper for DVB-S2 modulation schemes.
    
    Supports hard decision (bit output) and soft decision (LLR output) demapping.
    """
    
    def __init__(self, modulation: ModulationType):
        """Initialize demapper.
        
        Args:
            modulation: Modulation type (QPSK, 8PSK, etc.)
            
        Raises:
            DemapperError: If modulation is not supported.
        """
        self.modulation = modulation
        
        # Check supported modulations
        if modulation not in (ModulationType.QPSK, ModulationType.PSK_8):
            raise DemapperError(
                f"Modulation {modulation.value} not yet supported. "
                f"Only QPSK and 8PSK are currently implemented."
            )
        
        # Set bits per symbol
        self._bits_per_symbol = {
            ModulationType.QPSK: 2,
            ModulationType.PSK_8: 3,
        }[modulation]
        
        # Initialize constellation points
        self._init_constellation()
    
    @property
    def bits_per_symbol(self) -> int:
        """Get number of bits per symbol."""
        return self._bits_per_symbol
    
    def _init_constellation(self):
        """Initialize constellation points for the modulation."""
        if self.modulation == ModulationType.QPSK:
            # QPSK: 4 points on unit circle at 45, 135, 225, 315 degrees
            # DVB-S2 mapping: (b1, b0) -> (I, Q)
            # 00 -> (1/sqrt(2), 1/sqrt(2))
            # 01 -> (-1/sqrt(2), 1/sqrt(2))
            # 10 -> (1/sqrt(2), -1/sqrt(2))
            # 11 -> (-1/sqrt(2), -1/sqrt(2))
            scale = 1.0 / np.sqrt(2)
            self._constellation = np.array([
                scale + 1j * scale,     # 00
                -scale + 1j * scale,    # 01
                scale - 1j * scale,     # 10
                -scale - 1j * scale,    # 11
            ])
            # Bit mapping for LLR calculation
            self._bit_mapping = np.array([
                [0, 0],  # symbol 0
                [1, 0],  # symbol 1
                [0, 1],  # symbol 2
                [1, 1],  # symbol 3
            ])
            
        elif self.modulation == ModulationType.PSK_8:
            # 8PSK: 8 points on unit circle
            # DVB-S2 uses Gray coding
            angles = np.array([0, 1, 3, 2, 7, 6, 4, 5]) * np.pi / 4
            self._constellation = np.exp(1j * angles)
            # Gray code mapping for 8PSK (DVB-S2 standard)
            self._bit_mapping = np.array([
                [0, 0, 0],  # 0 deg
                [0, 0, 1],  # 45 deg
                [0, 1, 1],  # 135 deg
                [0, 1, 0],  # 90 deg
                [1, 1, 0],  # 315 deg (or -45)
                [1, 1, 1],  # 270 deg (or -90)
                [1, 0, 1],  # 225 deg (or -135)
                [1, 0, 0],  # 180 deg
            ])
    
    def demap_hard(self, symbols: np.ndarray) -> np.ndarray:
        """Hard decision demapping.
        
        Args:
            symbols: Complex symbol array
            
        Returns:
            Bit array (0s and 1s)
        """
        if len(symbols) == 0:
            return np.array([], dtype=np.uint8)
        
        # Find nearest constellation point for each symbol
        distances = np.abs(symbols[:, np.newaxis] - self._constellation)
        nearest_indices = np.argmin(distances, axis=1)
        
        # Map to bits
        bits = self._bit_mapping[nearest_indices].flatten()
        
        return bits.astype(np.uint8)
    
    def demap_soft(self, symbols: np.ndarray, sigma2: float) -> BitLLR:
        """Soft decision demapping (LLR calculation).
        
        Uses max-log approximation for LLR calculation:
        LLR(b) ≈ (min_{s: b=0} |r - s|^2 - min_{s: b=1} |r - s|^2) / (2*sigma2)
        
        Args:
            symbols: Complex symbol array
            sigma2: Noise variance
            
        Returns:
            LLR values as float32 array
            
        Raises:
            ValueError: If sigma2 is not positive.
        """
        if sigma2 <= 0:
            raise ValueError(f"Noise variance must be positive, got {sigma2}")
        
        if len(symbols) == 0:
            return np.array([], dtype=np.float32)
        
        num_symbols = len(symbols)
        num_bits = self._bits_per_symbol
        llr = np.zeros(num_symbols * num_bits, dtype=np.float32)
        
        for i, symbol in enumerate(symbols):
            # Calculate distances to all constellation points
            distances = np.abs(symbol - self._constellation) ** 2
            
            for bit_pos in range(num_bits):
                # Find min distance for bit = 0 and bit = 1
                mask_0 = self._bit_mapping[:, bit_pos] == 0
                mask_1 = self._bit_mapping[:, bit_pos] == 1
                
                min_dist_0 = np.min(distances[mask_0])
                min_dist_1 = np.min(distances[mask_1])
                
                # LLR = (d1^2 - d0^2) / (2*sigma2)
                # Positive LLR favors bit 0
                llr[i * num_bits + bit_pos] = (min_dist_1 - min_dist_0) / (2 * sigma2)
        
        return BitLLR(llr)
