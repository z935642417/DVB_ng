"""DVB-S2 test signal generator for integration testing.

Generates synthetic DVB-S2 signals for end-to-end testing.
"""

import numpy as np
from typing import Optional, Tuple

from dvb_ng.core.types import (
    ModulationType, CodeRate, RollOff, FrameType,
    DVB_S2_FECFRAME_SHORT, DVB_S2_FECFRAME_NORMAL
)
from dvb_ng.core.config import DVBS2Config


class TestSignalGenerator:
    """Generate synthetic DVB-S2 signals for testing."""
    
    def __init__(self, config: DVBS2Config):
        """Initialize signal generator."""
        self.config = config
        self.sps = int(config.sample_rate / config.symbol_rate)
        self._constellation = self._get_constellation()
    
    def _get_constellation(self) -> np.ndarray:
        """Get constellation points for current modulation."""
        if self.config.modulation == ModulationType.QPSK:
            scale = 1.0 / np.sqrt(2)
            return np.array([
                scale + 1j * scale,     # 00
                -scale + 1j * scale,    # 01
                scale - 1j * scale,     # 10
                -scale - 1j * scale,    # 11
            ])
        elif self.config.modulation == ModulationType.PSK_8:
            angles = np.array([0, 1, 3, 2, 7, 6, 4, 5]) * np.pi / 4
            return np.exp(1j * angles)
        else:
            raise ValueError(f"Modulation {self.config.modulation.value} not supported")
    
    def generate_bits(self, num_symbols: int) -> np.ndarray:
        """Generate random bits for modulation."""
        bits_per_symbol = self.config.get_bits_per_symbol()
        num_bits = num_symbols * bits_per_symbol
        return np.random.randint(0, 2, size=num_bits, dtype=np.uint8)
    
    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """Modulate bits to symbols."""
        bits_per_symbol = self.config.get_bits_per_symbol()
        num_symbols = len(bits) // bits_per_symbol
        bits = bits[:num_symbols * bits_per_symbol]
        
        symbols = np.zeros(num_symbols, dtype=np.complex64)
        
        for i in range(num_symbols):
            symbol_bits = bits[i * bits_per_symbol:(i + 1) * bits_per_symbol]
            symbol_idx = 0
            for j, bit in enumerate(symbol_bits):
                symbol_idx |= (int(bit) << j)
            symbols[i] = self._constellation[symbol_idx]
        
        return symbols
    
    def upsample(self, symbols: np.ndarray) -> np.ndarray:
        """Upsample symbols to sample rate."""
        from dvb_ng.dsp.rrc_filter import RRCFilter
        
        rrc = RRCFilter(
            sample_rate=self.config.sample_rate,
            symbol_rate=self.config.symbol_rate,
            rolloff=self.config.rolloff,
            span=8,
        )
        
        return rrc.pulse_shape(symbols)
    
    def add_noise(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """Add AWGN noise to signal."""
        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear
        
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(signal)) + 
            1j * np.random.randn(len(signal))
        )
        
        return signal + noise.astype(np.complex64)
    
    def add_frequency_offset(self, signal: np.ndarray, freq_offset_hz: float) -> np.ndarray:
        """Add frequency offset to signal."""
        t = np.arange(len(signal)) / self.config.sample_rate
        offset_signal = signal * np.exp(1j * 2 * np.pi * freq_offset_hz * t)
        return offset_signal.astype(np.complex64)
    
    def generate_signal(
        self,
        num_symbols: int,
        snr_db: float = 20.0,
        freq_offset_hz: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate complete test signal.
        
        Returns:
            Tuple of (generated_signal, original_bits)
        """
        bits = self.generate_bits(num_symbols)
        symbols = self.modulate(bits)
        samples = self.upsample(symbols)
        
        if freq_offset_hz != 0:
            samples = self.add_frequency_offset(samples, freq_offset_hz)
        
        if snr_db < 100:
            samples = self.add_noise(samples, snr_db)
        
        return samples, bits
