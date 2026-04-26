"""Bit deinterleaver for DVB-S2.

DVB-S2 uses column-wise bit interleaving before modulation to improve
error correction performance over bursty channels.

Interleaving structure:
    - Bits are written row-wise into a matrix
    - Bits are read column-wise for transmission
    - Deinterleaving reverses this process

Number of columns depends on modulation:
    - QPSK: 1 column (no interleaving needed)
    - 8PSK: 3 columns (3 bits per symbol)
    - 16APSK: 4 columns (4 bits per symbol)
    - 32APSK: 5 columns (5 bits per symbol)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from dvb_ng.core.types import ModulationType


@dataclass
class DeinterleaverConfig:
    """Configuration for bit deinterleaver.
    
    Attributes:
        modulation: Modulation type determining interleaving structure
    """
    modulation: ModulationType = ModulationType.QPSK


class BitDeinterleaver:
    """Bit deinterleaver for DVB-S2.
    
    Reverses the column-wise bit interleaving applied before modulation.
    
    Attributes:
        modulation: Modulation type
        num_columns: Number of interleaving columns
    """
    
    # Mapping from modulation to number of columns
    _MODULATION_COLUMNS = {
        ModulationType.QPSK: 1,
        ModulationType.PSK_8: 3,
        ModulationType.APSK_16: 4,
        ModulationType.APSK_32: 5,
    }
    
    def __init__(self, modulation: ModulationType):
        """Initialize bit deinterleaver.
        
        Args:
            modulation: Modulation type
        """
        self.modulation = modulation
        self.num_columns = self._MODULATION_COLUMNS.get(modulation, 1)
    
    def deinterleave(self, bits: np.ndarray) -> np.ndarray:
        """Deinterleave bit array.
        
        Reverses column-wise interleaving by:
        1. Writing bits column-wise into matrix
        2. Reading bits row-wise
        
        Args:
            bits: Interleaved bit array
        
        Returns:
            Deinterleaved bit array
        
        Raises:
            ValueError: If bits length is not valid
        """
        if len(bits) == 0:
            raise ValueError("Cannot deinterleave empty array")
        
        if self.num_columns == 1:
            # QPSK: no interleaving
            return bits.copy()
        
        if len(bits) % self.num_columns != 0:
            raise ValueError(
                f"Bit length {len(bits)} not divisible by {self.num_columns} "
                f"columns for {self.modulation.value}"
            )
        
        # Calculate matrix dimensions
        num_rows = len(bits) // self.num_columns
        
        # Reshape to matrix: bits were read column-wise, so write column-wise
        # Each column has num_rows elements
        matrix = bits.reshape((num_rows, self.num_columns), order='F')
        
        # Read row-wise to deinterleave
        deinterleaved = matrix.reshape(-1, order='C')
        
        return deinterleaved.astype(np.uint8)
    
    def interleave(self, bits: np.ndarray) -> np.ndarray:
        """Interleave bit array.
        
        Applies column-wise interleaving by:
        1. Writing bits row-wise into matrix
        2. Reading bits column-wise
        
        Args:
            bits: Original bit array
        
        Returns:
            Interleaved bit array
        
        Raises:
            ValueError: If bits length is not valid
        """
        if len(bits) == 0:
            raise ValueError("Cannot interleave empty array")
        
        if self.num_columns == 1:
            # QPSK: no interleaving
            return bits.copy()
        
        if len(bits) % self.num_columns != 0:
            raise ValueError(
                f"Bit length {len(bits)} not divisible by {self.num_columns} "
                f"columns for {self.modulation.value}"
            )
        
        # Calculate matrix dimensions
        num_rows = len(bits) // self.num_columns
        
        # Reshape to matrix: write row-wise
        matrix = bits.reshape((num_rows, self.num_columns), order='C')
        
        # Read column-wise to interleave
        interleaved = matrix.reshape(-1, order='F')
        
        return interleaved.astype(np.uint8)


# Export
__all__ = [
    'BitDeinterleaver',
    'DeinterleaverConfig',
]