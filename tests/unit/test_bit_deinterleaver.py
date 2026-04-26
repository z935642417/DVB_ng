"""Tests for bit deinterleaver in DVB-S2 FEC chain.

DVB-S2 uses column-wise bit interleaving before modulation.
The deinterleaver reverses this process.

Interleaving parameters depend on modulation:
    - QPSK: No interleaving (1 bit per symbol)
    - 8PSK: 3 columns (3 bits per symbol)
    - 16APSK: 4 columns (4 bits per symbol)
    - 32APSK: 5 columns (5 bits per symbol)
"""

import numpy as np
import pytest

from dvb_ng.fec.bit_deinterleaver import BitDeinterleaver, DeinterleaverConfig
from dvb_ng.core.types import ModulationType


class TestDeinterleaverConfig:
    """Test deinterleaver configuration."""

    def test_default_config(self):
        """Test default configuration."""
        config = DeinterleaverConfig()
        assert config.modulation == ModulationType.QPSK

    def test_config_with_modulation(self):
        """Test configuration with specific modulation."""
        config = DeinterleaverConfig(modulation=ModulationType.PSK_8)
        assert config.modulation == ModulationType.PSK_8


class TestBitDeinterleaverCreation:
    """Test bit deinterleaver creation."""

    def test_deinterleaver_creation_qpsk(self):
        """Test creating deinterleaver for QPSK."""
        deint = BitDeinterleaver(ModulationType.QPSK)
        assert deint.modulation == ModulationType.QPSK
        assert deint.num_columns == 1

    def test_deinterleaver_creation_8psk(self):
        """Test creating deinterleaver for 8PSK."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        assert deint.modulation == ModulationType.PSK_8
        assert deint.num_columns == 3

    def test_deinterleaver_creation_16apsk(self):
        """Test creating deinterleaver for 16APSK."""
        deint = BitDeinterleaver(ModulationType.APSK_16)
        assert deint.num_columns == 4

    def test_deinterleaver_creation_32apsk(self):
        """Test creating deinterleaver for 32APSK."""
        deint = BitDeinterleaver(ModulationType.APSK_32)
        assert deint.num_columns == 5


class TestBitDeinterleaving:
    """Test bit deinterleaving operations."""

    def test_deinterleave_qpsk_no_change(self):
        """Test QPSK deinterleaving (no change expected)."""
        deint = BitDeinterleaver(ModulationType.QPSK)
        
        # QPSK has 1 column, so no interleaving
        bits = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=np.uint8)
        result = deint.deinterleave(bits)
        
        assert np.array_equal(result, bits)

    def test_deinterleave_8psk_basic(self):
        """Test 8PSK deinterleaving."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        
        # 8PSK has 3 columns
        # Input: 12 bits (3 columns x 4 rows)
        # Interleaved: read column-wise
        # Deinterleaved: read row-wise
        bits = np.array([
            1, 0, 1,  # Column 0
            0, 1, 0,  # Column 1
            1, 1, 0,  # Column 2
            0, 0, 1,  # Column 3
        ], dtype=np.uint8)
        
        result = deint.deinterleave(bits)
        
        assert len(result) == 12
        assert result.dtype == np.uint8

    def test_deinterleave_preserves_length(self):
        """Test deinterleaving preserves bit array length."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        
        # Length must be divisible by num_columns
        bits = np.random.randint(0, 2, 300, dtype=np.uint8)
        result = deint.deinterleave(bits)
        
        assert len(result) == len(bits)

    def test_deinterleave_inverse_of_interleave(self):
        """Test deinterleave is inverse of interleave."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        
        # Original bits
        original = np.array([
            1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1
        ], dtype=np.uint8)
        
        # Interleave then deinterleave
        interleaved = deint.interleave(original)
        deinterleaved = deint.deinterleave(interleaved)
        
        assert np.array_equal(original, deinterleaved)


class TestBitInterleaving:
    """Test bit interleaving operations."""

    def test_interleave_8psk_basic(self):
        """Test 8PSK interleaving."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        
        bits = np.array([
            1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1
        ], dtype=np.uint8)
        
        result = deint.interleave(bits)
        
        assert len(result) == 12
        assert result.dtype == np.uint8

    def test_interleave_qpsk_no_change(self):
        """Test QPSK interleaving (no change expected)."""
        deint = BitDeinterleaver(ModulationType.QPSK)
        
        bits = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=np.uint8)
        result = deint.interleave(bits)
        
        assert np.array_equal(result, bits)


class TestBitDeinterleaverValidation:
    """Test input validation."""

    def test_deinterleave_wrong_length_raises_error(self):
        """Test deinterleaving with wrong length raises error."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        
        # 8PSK requires length divisible by 3
        wrong_bits = np.array([1, 0, 1, 0], dtype=np.uint8)  # 4 bits, not divisible by 3
        
        with pytest.raises(ValueError):
            deint.deinterleave(wrong_bits)

    def test_empty_array_raises_error(self):
        """Test deinterleaving empty array raises error."""
        deint = BitDeinterleaver(ModulationType.PSK_8)
        
        empty_bits = np.array([], dtype=np.uint8)
        
        with pytest.raises(ValueError):
            deint.deinterleave(empty_bits)


class TestAllModulations:
    """Test deinterleaver for all modulations."""

    @pytest.mark.parametrize("modulation", [
        ModulationType.QPSK,
        ModulationType.PSK_8,
        ModulationType.APSK_16,
        ModulationType.APSK_32,
    ])
    def test_interleave_deinterleave_roundtrip(self, modulation):
        """Test interleave/deinterleave roundtrip for all modulations."""
        deint = BitDeinterleaver(modulation)
        
        num_cols = deint.num_columns
        # Create test data divisible by num_columns
        test_len = 300
        original = np.random.randint(0, 2, test_len, dtype=np.uint8)
        
        interleaved = deint.interleave(original)
        deinterleaved = deint.deinterleave(interleaved)
        
        assert np.array_equal(original, deinterleaved)
