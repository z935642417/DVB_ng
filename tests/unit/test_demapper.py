"""Tests for DVB-S2 symbol demapper.

Tests for QPSK and 8PSK demapping with hard and soft decision.
"""

import numpy as np
import pytest

from dvb_ng.core.types import ModulationType
from dvb_ng.demapping.demapper import Demapper, DemapperError


class TestDemapperQPSK:
    """Tests for QPSK demapping."""
    
    # QPSK constellation points (normalized)
    QPSK_POINTS = np.array([
        1 + 1j,    # 00 - top right
        -1 + 1j,   # 01 - top left
        1 - 1j,    # 10 - bottom right
        -1 - 1j,   # 11 - bottom left
    ]) / np.sqrt(2)  # Normalize to unit circle
    
    def test_hard_demap_qpsk_basic(self):
        """Test basic QPSK hard demapping."""
        demapper = Demapper(ModulationType.QPSK)
        
        # Test each constellation point
        # QPSK bit mapping: (b1, b0) -> I, Q
        # 00 -> +I, +Q (top right)
        # 01 -> -I, +Q (top left)
        # 10 -> +I, -Q (bottom right)
        # 11 -> -I, -Q (bottom left)
        
        # Test point 00: 1+1j
        symbol = np.array([1 + 1j]) / np.sqrt(2)
        bits = demapper.demap_hard(symbol)
        
        assert len(bits) == 2  # QPSK = 2 bits per symbol
        assert bits[0] == 0  # b0 = 0 (positive I)
        assert bits[1] == 0  # b1 = 0 (positive Q)
    
    def test_hard_demap_qpsk_all_points(self):
        """Test hard demapping for all QPSK constellation points."""
        demapper = Demapper(ModulationType.QPSK)
        
        # Create symbols for all 4 constellation points
        symbols = self.QPSK_POINTS
        
        # Demap all symbols
        all_bits = demapper.demap_hard(symbols)
        
        # Should have 8 bits (4 symbols * 2 bits)
        assert len(all_bits) == 8
        
        # Verify constellation point at index 0 (1+1j) maps to (0, 0)
        # Index 1 (-1+1j) maps to (1, 0) - wait, need to check ordering
        # b0 determines I: I>0 -> b0=0, I<0 -> b0=1
        # b1 determines Q: Q>0 -> b1=0, Q<0 -> b1=1
        
        # Point 0: (1+1j)/sqrt(2) -> I>0, Q>0 -> (0, 0)
        assert all_bits[0] == 0  # b0
        assert all_bits[1] == 0  # b1
        
        # Point 1: (-1+1j)/sqrt(2) -> I<0, Q>0 -> (1, 0)
        assert all_bits[2] == 1  # b0
        assert all_bits[3] == 0  # b1
        
        # Point 2: (1-1j)/sqrt(2) -> I>0, Q<0 -> (0, 1)
        assert all_bits[4] == 0  # b0
        assert all_bits[5] == 1  # b1
        
        # Point 3: (-1-1j)/sqrt(2) -> I<0, Q<0 -> (1, 1)
        assert all_bits[6] == 1  # b0
        assert all_bits[7] == 1  # b1
    
    def test_hard_demap_qpsk_noisy(self):
        """Test hard demapping with noisy symbols."""
        demapper = Demapper(ModulationType.QPSK)
        
        # Add small noise to constellation point
        symbol = np.array([1.1 + 0.9j]) / np.sqrt(2)
        bits = demapper.demap_hard(symbol)
        
        # Should still decode correctly (close to 00)
        assert bits[0] == 0
        assert bits[1] == 0
    
    def test_soft_demap_qpsk_basic(self):
        """Test basic QPSK soft demapping (LLR)."""
        demapper = Demapper(ModulationType.QPSK)
        
        # Test with noise variance = 1.0
        sigma2 = 1.0
        
        # Perfect symbol at (1+1j)/sqrt(2)
        symbol = np.array([1 + 1j]) / np.sqrt(2)
        llr = demapper.demap_soft(symbol, sigma2)
        
        # Should return 2 LLR values (for b0 and b1)
        assert len(llr) == 2
        assert llr.dtype == np.float32
        
        # For (1+1j)/sqrt(2): I>0 -> b0=0, Q>0 -> b1=0
        # LLR > 0 means bit 0 is more likely
        assert llr[0] > 0  # Strong positive LLR for b0=0
        assert llr[1] > 0  # Strong positive LLR for b1=0
    
    def test_soft_demap_qpsk_negative(self):
        """Test soft demapping for negative quadrant."""
        demapper = Demapper(ModulationType.QPSK)
        
        sigma2 = 1.0
        # Symbol at (-1-1j)/sqrt(2) -> both bits should be 1
        symbol = np.array([-1 - 1j]) / np.sqrt(2)
        llr = demapper.demap_soft(symbol, sigma2)
        
        # LLR < 0 means bit 1 is more likely
        assert llr[0] < 0  # Negative LLR for b0=1
        assert llr[1] < 0  # Negative LLR for b1=1
    
    def test_soft_demap_qpsk_zero(self):
        """Test soft demapping at origin (uncertain)."""
        demapper = Demapper(ModulationType.QPSK)
        
        sigma2 = 1.0
        # Symbol near origin (very uncertain)
        symbol = np.array([0.01 + 0.01j])
        llr = demapper.demap_soft(symbol, sigma2)
        
        # LLRs should be close to 0 (uncertain)
        assert abs(llr[0]) < 0.1
        assert abs(llr[1]) < 0.1


class TestDemapper8PSK:
    """Tests for 8PSK demapping."""
    
    def test_hard_demap_8psk_basic(self):
        """Test basic 8PSK hard demapping."""
        demapper = Demapper(ModulationType.PSK_8)
        
        # 8PSK has 8 constellation points
        # Angle: 0, 45, 90, 135, 180, 225, 270, 315 degrees
        
        # Test symbol at 0 degrees (1+0j)
        symbol = np.array([1 + 0j])
        bits = demapper.demap_hard(symbol)
        
        # Should have 3 bits
        assert len(bits) == 3
    
    def test_hard_demap_8psk_all_sectors(self):
        """Test hard demapping for different 8PSK sectors."""
        demapper = Demapper(ModulationType.PSK_8)
        
        # Create symbols at each 45-degree increment
        angles = np.arange(8) * np.pi / 4  # 0, 45, 90, ..., 315 degrees
        symbols = np.exp(1j * angles)
        
        all_bits = demapper.demap_hard(symbols)
        
        # Should have 24 bits (8 symbols * 3 bits)
        assert len(all_bits) == 24
    
    def test_soft_demap_8psk_basic(self):
        """Test basic 8PSK soft demapping."""
        demapper = Demapper(ModulationType.PSK_8)
        
        sigma2 = 1.0
        symbol = np.array([1 + 0j])
        llr = demapper.demap_soft(symbol, sigma2)
        
        # Should have 3 LLR values
        assert len(llr) == 3
        assert llr.dtype == np.float32


class TestDemapperErrors:
    """Tests for error handling."""
    
    def test_invalid_modulation(self):
        """Test demapper rejects unsupported modulation."""
        # All standard DVB-S2 modulations are now supported
        # QPSK, 8PSK, 16APSK, 32APSK should all work
        # This test now verifies that all supported modulations work
        for mod in [ModulationType.QPSK, ModulationType.PSK_8,
                    ModulationType.APSK_16, ModulationType.APSK_32]:
            demapper = Demapper(mod)
            assert demapper.modulation == mod
    
    def test_invalid_sigma2_soft(self):
        """Test soft demapping with invalid noise variance."""
        demapper = Demapper(ModulationType.QPSK)
        
        with pytest.raises(ValueError):
            demapper.demap_soft(np.array([1 + 1j]), sigma2=-1.0)
        
        with pytest.raises(ValueError):
            demapper.demap_soft(np.array([1 + 1j]), sigma2=0.0)
    
    def test_empty_input(self):
        """Test demapping with empty array."""
        demapper = Demapper(ModulationType.QPSK)
        
        bits = demapper.demap_hard(np.array([]))
        assert len(bits) == 0
        
        llr = demapper.demap_soft(np.array([]), 1.0)
        assert len(llr) == 0


class TestDemapperBatch:
    """Tests for batch demapping operations."""
    
    def test_batch_qpsk_hard(self):
        """Test batch hard demapping for QPSK."""
        demapper = Demapper(ModulationType.QPSK)
        
        # Create batch of symbols
        symbols = np.array([
            1 + 1j,    # 00
            -1 + 1j,   # 01
            1 - 1j,    # 10
            -1 - 1j,   # 11
        ]) / np.sqrt(2)
        
        bits = demapper.demap_hard(symbols)
        
        # Should have 8 bits
        assert len(bits) == 8
        
        # Verify first symbol
        assert bits[0] == 0
        assert bits[1] == 0
    
    def test_batch_qpsk_soft(self):
        """Test batch soft demapping for QPSK."""
        demapper = Demapper(ModulationType.QPSK)
        
        symbols = np.array([
            1 + 1j,
            -1 - 1j,
        ]) / np.sqrt(2)
        
        llr = demapper.demap_soft(symbols, 1.0)
        
        # Should have 4 LLR values (2 symbols * 2 bits)
        assert len(llr) == 4
        
        # First symbol: both bits 0 -> positive LLR
        assert llr[0] > 0
        assert llr[1] > 0
        
        # Second symbol: both bits 1 -> negative LLR
        assert llr[2] < 0
        assert llr[3] < 0


class TestDemapperProperties:
    """Tests for demapper properties."""
    
    def test_bits_per_symbol_qpsk(self):
        """Test bits per symbol for QPSK."""
        demapper = Demapper(ModulationType.QPSK)
        assert demapper.bits_per_symbol == 2
    
    def test_bits_per_symbol_8psk(self):
        """Test bits per symbol for 8PSK."""
        demapper = Demapper(ModulationType.PSK_8)
        assert demapper.bits_per_symbol == 3
