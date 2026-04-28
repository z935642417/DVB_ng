"""DVB-S2 symbol demapper.

Supports hard and soft decision demapping for QPSK, 8PSK, 16APSK, and 32APSK.
"""

import numpy as np
from typing import Union, Optional

from dvb_ng.core.types import ModulationType, BitLLR, CodeRate
from dvb_ng.demapping.apsk_high import (
    get_64apsk_constellation, get_128apsk_constellation, get_256apsk_constellation,
)


class DemapperError(ValueError):
    """Raised when demapping operation fails."""
    pass


# DVB-S2 APSK gamma parameters (radius ratios) for different code rates
# Values from DVB-S2 standard EN 302 307
_APSK_16_GAMMA1 = {
    # Format: code_rate: gamma1 (inner/outer radius ratio)
    CodeRate.R_2_3: 0.414,
    CodeRate.R_3_4: 0.414,
    CodeRate.R_4_5: 0.414,
    CodeRate.R_5_6: 0.414,
    CodeRate.R_8_9: 0.414,
    CodeRate.R_9_10: 0.414,
}

_APSK_32_GAMMA1 = {
    # Format: code_rate: gamma1 (inner/outer radius ratio)
    CodeRate.R_3_4: 0.414,
    CodeRate.R_4_5: 0.414,
    CodeRate.R_5_6: 0.414,
    CodeRate.R_8_9: 0.414,
    CodeRate.R_9_10: 0.414,
}

_APSK_32_GAMMA2 = {
    # Format: code_rate: gamma2 (middle/outer radius ratio)
    CodeRate.R_3_4: 0.667,
    CodeRate.R_4_5: 0.667,
    CodeRate.R_5_6: 0.667,
    CodeRate.R_8_9: 0.667,
    CodeRate.R_9_10: 0.667,
}


class Demapper:
    """Symbol demapper for DVB-S2 modulation schemes.
    
    Supports hard decision (bit output) and soft decision (LLR output) demapping.
    """
    
    def __init__(
        self,
        modulation: ModulationType,
        code_rate: Optional[CodeRate] = None
    ):
        """Initialize demapper.
        
        Args:
            modulation: Modulation type (QPSK, 8PSK, 16APSK, 32APSK)
            code_rate: Code rate for APSK modulations (required for 16APSK/32APSK)
            
        Raises:
            DemapperError: If modulation is not supported.
        """
        self.modulation = modulation
        self.code_rate = code_rate
        
        # Check supported modulations
        if modulation not in (
            ModulationType.QPSK,
            ModulationType.PSK_8,
            ModulationType.APSK_16,
            ModulationType.APSK_32,
            ModulationType.APSK_64,
            ModulationType.APSK_128,
            ModulationType.APSK_256,
        ):
            raise DemapperError(
                f"Modulation {modulation.value} not supported. "
                f"Supported: QPSK, 8PSK, 16APSK, 32APSK, 64APSK, 128APSK, 256APSK"
            )
        
        # Set bits per symbol
        self._bits_per_symbol = {
            ModulationType.QPSK: 2,
            ModulationType.PSK_8: 3,
            ModulationType.APSK_16: 4,
            ModulationType.APSK_32: 5,
            ModulationType.APSK_64: 6,
            ModulationType.APSK_128: 7,
            ModulationType.APSK_256: 8,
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
            self._init_qpsk()
        elif self.modulation == ModulationType.PSK_8:
            self._init_8psk()
        elif self.modulation == ModulationType.APSK_16:
            self._init_16apsk()
        elif self.modulation == ModulationType.APSK_32:
            self._init_32apsk()
        elif self.modulation == ModulationType.APSK_64:
            self._init_64apsk()
        elif self.modulation == ModulationType.APSK_128:
            self._init_128apsk()
        elif self.modulation == ModulationType.APSK_256:
            self._init_256apsk()
    
    def _init_qpsk(self):
        """Initialize QPSK constellation."""
        # QPSK: 4 points on unit circle at 45, 135, 225, 315 degrees
        # DVB-S2 mapping: (b1, b0) -> (I, Q)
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
    
    def _init_8psk(self):
        """Initialize 8PSK constellation."""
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
    
    def _init_16apsk(self):
        """Initialize 16APSK constellation (4+12 rings).
        
        16APSK constellation structure:
        - Inner ring: 4 points at radius gamma1 * r_norm, angles 45°, 135°, 225°, 315°
        - Outer ring: 12 points at radius r_norm, angles 0°, 30°, 60°, ..., 330°
        """
        # Get gamma1 for the code rate (default to R_2_3 if not specified)
        code_rate = self.code_rate or CodeRate.R_2_3
        gamma1 = _APSK_16_GAMMA1.get(code_rate, 0.414)
        
        # Generate constellation points
        constellation = []
        bit_mapping = []
        
        # Inner ring: 4 points at 45°, 135°, 225°, 315°
        inner_angles = np.array([45, 135, 225, 315]) * np.pi / 180
        for i, angle in enumerate(inner_angles):
            constellation.append(gamma1 * np.exp(1j * angle))
            # Map to bits (4 bits per symbol for 16APSK)
            # Use DVB-S2 bit mapping
            bits = [
                (i >> 0) & 1,
                (i >> 1) & 1,
                0,
                0
            ]
            bit_mapping.append(bits)
        
        # Outer ring: 12 points at 0°, 30°, 60°, ..., 330°
        outer_angles = np.arange(0, 360, 30) * np.pi / 180
        for i, angle in enumerate(outer_angles):
            constellation.append(1.0 * np.exp(1j * angle))
            # Map to bits
            bits = [
                (i >> 0) & 1,
                (i >> 1) & 1,
                (i >> 2) & 1,
                1
            ]
            bit_mapping.append(bits)
        
        self._constellation = np.array(constellation, dtype=np.complex64)
        self._bit_mapping = np.array(bit_mapping, dtype=np.uint8)
        
        # Normalize to average power = 1
        self._normalize_power()
    
    def _init_32apsk(self):
        """Initialize 32APSK constellation (4+12+16 rings).
        
        32APSK constellation structure:
        - Inner ring: 4 points at radius gamma1 * r_norm, angles 45°, 135°, 225°, 315°
        - Middle ring: 12 points at radius gamma2 * r_norm, angles 0°, 30°, 60°, ..., 330°
        - Outer ring: 16 points at radius r_norm, angles 0°, 22.5°, 45°, ..., 337.5°
        """
        # Get gamma parameters for the code rate (default to R_3_4 if not specified)
        code_rate = self.code_rate or CodeRate.R_3_4
        gamma1 = _APSK_32_GAMMA1.get(code_rate, 0.414)
        gamma2 = _APSK_32_GAMMA2.get(code_rate, 0.667)
        
        # Generate constellation points
        constellation = []
        bit_mapping = []
        
        # Inner ring: 4 points at 45°, 135°, 225°, 315°
        inner_angles = np.array([45, 135, 225, 315]) * np.pi / 180
        for i, angle in enumerate(inner_angles):
            constellation.append(gamma1 * np.exp(1j * angle))
            bits = [
                (i >> 0) & 1,
                (i >> 1) & 1,
                0,
                0,
                0
            ]
            bit_mapping.append(bits)
        
        # Middle ring: 12 points at 0°, 30°, 60°, ..., 330°
        middle_angles = np.arange(0, 360, 30) * np.pi / 180
        for i, angle in enumerate(middle_angles):
            constellation.append(gamma2 * np.exp(1j * angle))
            bits = [
                (i >> 0) & 1,
                (i >> 1) & 1,
                (i >> 2) & 1,
                1,
                0
            ]
            bit_mapping.append(bits)
        
        # Outer ring: 16 points at 0°, 22.5°, 45°, ..., 337.5°
        outer_angles = np.arange(0, 360, 22.5) * np.pi / 180
        for i, angle in enumerate(outer_angles):
            constellation.append(1.0 * np.exp(1j * angle))
            bits = [
                (i >> 0) & 1,
                (i >> 1) & 1,
                (i >> 2) & 1,
                (i >> 3) & 1,
                1
            ]
            bit_mapping.append(bits)
        
        self._constellation = np.array(constellation, dtype=np.complex64)
        self._bit_mapping = np.array(bit_mapping, dtype=np.uint8)
        
        # Normalize to average power = 1
        self._normalize_power()
    
    def _init_64apsk(self):
        self._constellation, self._bit_mapping = get_64apsk_constellation(self.code_rate or CodeRate.R_3_4)
        self._constellation = self._constellation.astype(np.complex64)

    def _init_128apsk(self):
        self._constellation, self._bit_mapping = get_128apsk_constellation(self.code_rate or CodeRate.R_3_4)
        self._constellation = self._constellation.astype(np.complex64)

    def _init_256apsk(self):
        self._constellation, self._bit_mapping = get_256apsk_constellation(self.code_rate or CodeRate.R_3_4)
        self._constellation = self._constellation.astype(np.complex64)
    
    def _normalize_power(self):
        """Normalize constellation to average power = 1."""
        power = np.abs(self._constellation) ** 2
        avg_power = np.mean(power)
        
        if avg_power > 0:
            scale = 1.0 / np.sqrt(avg_power)
            self._constellation *= scale
    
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
