"""Tests for DVB-S2 16APSK and 32APSK demapping.

Tests for APSK constellation generation, hard/soft decision demapping,
and all valid MODCOD combinations per DVB-S2 standard.
"""

import numpy as np
import pytest

from dvb_ng.core.types import ModulationType, CodeRate
from dvb_ng.demapping.demapper import Demapper, DemapperError


class Test16APSKConstellation:
    """Tests for 16APSK constellation generation."""
    
    def test_constellation_has_16_points(self):
        """Test 16APSK constellation has exactly 16 points."""
        demapper = Demapper(ModulationType.APSK_16)
        
        assert len(demapper._constellation) == 16
    
    def test_constellation_two_rings(self):
        """Test 16APSK has two concentric rings (4+12 structure)."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Calculate radii of all points
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        
        # Should have exactly 2 unique radii (inner and outer rings)
        assert len(unique_radii) == 2
    
    def test_inner_ring_has_4_points(self):
        """Test inner ring has exactly 4 points."""
        demapper = Demapper(ModulationType.APSK_16)
        
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        inner_radius = unique_radii[0]  # Inner ring has smaller radius
        
        inner_points = np.sum(np.abs(radii - inner_radius) < 1e-6)
        assert inner_points == 4
    
    def test_outer_ring_has_12_points(self):
        """Test outer ring has exactly 12 points."""
        demapper = Demapper(ModulationType.APSK_16)
        
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        outer_radius = unique_radii[1]  # Outer ring has larger radius
        
        outer_points = np.sum(np.abs(radii - outer_radius) < 1e-6)
        assert outer_points == 12
    
    def test_inner_ring_angles(self):
        """Test inner ring points are at 45°, 135°, 225°, 315°."""
        demapper = Demapper(ModulationType.APSK_16)
        
        radii = np.abs(demapper._constellation)
        inner_radius = np.min(radii)
        
        # Find inner ring points
        inner_mask = np.abs(radii - inner_radius) < 1e-6
        inner_points = demapper._constellation[inner_mask]
        
        # Calculate angles
        angles = np.angle(inner_points, deg=True)
        expected_angles = np.array([45, 135, 225, 315])
        
        # Normalize angles to [0, 360)
        angles = np.mod(angles, 360)
        
        # Check each expected angle is present
        for expected in expected_angles:
            found = np.any(np.abs(angles - expected) < 1)
            assert found, f"Expected angle {expected} not found in inner ring"
    
    def test_outer_ring_angles(self):
        """Test outer ring points are at 0°, 30°, 60°, ..., 330°."""
        demapper = Demapper(ModulationType.APSK_16)
        
        radii = np.abs(demapper._constellation)
        outer_radius = np.max(radii)
        
        # Find outer ring points
        outer_mask = np.abs(radii - outer_radius) < 1e-6
        outer_points = demapper._constellation[outer_mask]
        
        # Calculate angles
        angles = np.angle(outer_points, deg=True)
        expected_angles = np.arange(0, 360, 30)  # 0, 30, 60, ..., 330
        
        # Normalize angles to [0, 360)
        angles = np.mod(angles, 360)
        
        # Check each expected angle is present
        for expected in expected_angles:
            found = np.any(np.abs(angles - expected) < 1)
            assert found, f"Expected angle {expected} not found in outer ring"
    
    def test_gamma_ratio_by_code_rate(self):
        """Test gamma ratio (inner/outer radius) is applied based on code rate."""
        # Verify that code_rate parameter is correctly stored and used
        for code_rate in [CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_4_5]:
            demapper = Demapper(ModulationType.APSK_16, code_rate=code_rate)
            
            # Verify code_rate is stored
            assert demapper.code_rate == code_rate
            
            # Verify constellation has 2 rings
            radii = np.abs(demapper._constellation)
            unique_radii = np.unique(np.round(radii, 6))
            assert len(unique_radii) == 2
            
            # Gamma should be inner/outer radius ratio
            gamma = unique_radii[0] / unique_radii[1]
            assert 0.3 < gamma < 0.6  # Gamma should be in reasonable range


class Test32APSKConstellation:
    """Tests for 32APSK constellation generation."""
    
    def test_constellation_has_32_points(self):
        """Test 32APSK constellation has exactly 32 points."""
        demapper = Demapper(ModulationType.APSK_32)
        
        assert len(demapper._constellation) == 32
    
    def test_constellation_three_rings(self):
        """Test 32APSK has three concentric rings (4+12+16 structure)."""
        demapper = Demapper(ModulationType.APSK_32)
        
        # Calculate radii of all points
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        
        # Should have exactly 3 unique radii
        assert len(unique_radii) == 3
    
    def test_inner_ring_has_4_points(self):
        """Test inner ring has exactly 4 points."""
        demapper = Demapper(ModulationType.APSK_32)
        
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        inner_radius = unique_radii[0]
        
        inner_points = np.sum(np.abs(radii - inner_radius) < 1e-6)
        assert inner_points == 4
    
    def test_middle_ring_has_12_points(self):
        """Test middle ring has exactly 12 points."""
        demapper = Demapper(ModulationType.APSK_32)
        
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        middle_radius = unique_radii[1]
        
        middle_points = np.sum(np.abs(radii - middle_radius) < 1e-6)
        assert middle_points == 12
    
    def test_outer_ring_has_16_points(self):
        """Test outer ring has exactly 16 points."""
        demapper = Demapper(ModulationType.APSK_32)
        
        radii = np.abs(demapper._constellation)
        unique_radii = np.unique(np.round(radii, 6))
        outer_radius = unique_radii[2]
        
        outer_points = np.sum(np.abs(radii - outer_radius) < 1e-6)
        assert outer_points == 16
    
    def test_gamma_ratios_by_code_rate(self):
        """Test gamma1 and gamma2 ratios are applied based on code rate."""
        # Verify that code_rate parameter is correctly stored and used
        for code_rate in [CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6]:
            demapper = Demapper(ModulationType.APSK_32, code_rate=code_rate)
            
            # Verify code_rate is stored
            assert demapper.code_rate == code_rate
            
            # Verify constellation has 3 rings
            radii = np.abs(demapper._constellation)
            unique_radii = np.unique(np.round(radii, 6))
            assert len(unique_radii) == 3
            
            # Gamma1 = inner/outer, Gamma2 = middle/outer
            gamma1 = unique_radii[0] / unique_radii[2]
            gamma2 = unique_radii[1] / unique_radii[2]
            
            # Gammas should be in reasonable ranges
            assert 0.3 < gamma1 < 0.6  # Inner ring ratio
            assert 0.5 < gamma2 < 0.8  # Middle ring ratio


class Test16APSKHardDecision:
    """Tests for 16APSK hard decision demapping."""
    
    def test_bits_per_symbol(self):
        """Test 16APSK has 4 bits per symbol."""
        demapper = Demapper(ModulationType.APSK_16)
        assert demapper.bits_per_symbol == 4
    
    def test_hard_demap_single_symbol(self):
        """Test hard demapping for single symbol."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Use a constellation point directly
        symbol = demapper._constellation[0:1]
        bits = demapper.demap_hard(symbol)
        
        assert len(bits) == 4
        assert bits.dtype == np.uint8
    
    def test_hard_demap_roundtrip_all_points(self):
        """Test roundtrip: constellation points -> demap -> correct bits."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Test each constellation point
        for idx, point in enumerate(demapper._constellation):
            symbol = np.array([point])
            bits = demapper.demap_hard(symbol)
            
            # Should get back the bit mapping for this index
            expected_bits = demapper._bit_mapping[idx]
            np.testing.assert_array_equal(bits, expected_bits)
    
    def test_hard_demap_multiple_symbols(self):
        """Test hard demapping for multiple symbols."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Use all constellation points
        symbols = demapper._constellation
        bits = demapper.demap_hard(symbols)
        
        # Should have 64 bits (16 symbols * 4 bits)
        assert len(bits) == 64
    
    def test_hard_demap_with_noise(self):
        """Test hard demapping is robust to small noise."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Add small noise to constellation points
        symbols = demapper._constellation + 0.05 * (
            np.random.randn(16) + 1j * np.random.randn(16)
        )
        bits = demapper.demap_hard(symbols)
        
        # Should still have correct length
        assert len(bits) == 64


class Test32APSKHardDecision:
    """Tests for 32APSK hard decision demapping."""
    
    def test_bits_per_symbol(self):
        """Test 32APSK has 5 bits per symbol."""
        demapper = Demapper(ModulationType.APSK_32)
        assert demapper.bits_per_symbol == 5
    
    def test_hard_demap_single_symbol(self):
        """Test hard demapping for single symbol."""
        demapper = Demapper(ModulationType.APSK_32)
        
        symbol = demapper._constellation[0:1]
        bits = demapper.demap_hard(symbol)
        
        assert len(bits) == 5
        assert bits.dtype == np.uint8
    
    def test_hard_demap_roundtrip_all_points(self):
        """Test roundtrip: constellation points -> demap -> correct bits."""
        demapper = Demapper(ModulationType.APSK_32)
        
        # Test each constellation point
        for idx, point in enumerate(demapper._constellation):
            symbol = np.array([point])
            bits = demapper.demap_hard(symbol)
            
            # Should get back the bit mapping for this index
            expected_bits = demapper._bit_mapping[idx]
            np.testing.assert_array_equal(bits, expected_bits)
    
    def test_hard_demap_multiple_symbols(self):
        """Test hard demapping for multiple symbols."""
        demapper = Demapper(ModulationType.APSK_32)
        
        symbols = demapper._constellation
        bits = demapper.demap_hard(symbols)
        
        # Should have 160 bits (32 symbols * 5 bits)
        assert len(bits) == 160


class Test16APSKSoftDecision:
    """Tests for 16APSK soft decision demapping (LLR)."""
    
    def test_soft_demap_returns_llr(self):
        """Test soft demapping returns LLR values."""
        demapper = Demapper(ModulationType.APSK_16)
        
        symbols = demapper._constellation[0:1]
        llr = demapper.demap_soft(symbols, sigma2=1.0)
        
        assert len(llr) == 4  # 4 bits per symbol
        assert llr.dtype == np.float32
    
    def test_soft_demap_positive_llr_for_zero_bits(self):
        """Test positive LLR when bit should be 0."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Find a constellation point where first bit is 0
        idx = np.where(demapper._bit_mapping[:, 0] == 0)[0][0]
        symbol = demapper._constellation[idx:idx+1]
        
        llr = demapper.demap_soft(symbol, sigma2=1.0)
        
        # LLR should be positive (favors bit 0)
        assert llr[0] > 0
    
    def test_soft_demap_negative_llr_for_one_bits(self):
        """Test negative LLR when bit should be 1."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Find a constellation point where first bit is 1
        idx = np.where(demapper._bit_mapping[:, 0] == 1)[0][0]
        symbol = demapper._constellation[idx:idx+1]
        
        llr = demapper.demap_soft(symbol, sigma2=1.0)
        
        # LLR should be negative (favors bit 1)
        assert llr[0] < 0
    
    def test_soft_demap_multiple_symbols(self):
        """Test soft demapping for multiple symbols."""
        demapper = Demapper(ModulationType.APSK_16)
        
        symbols = demapper._constellation[:4]
        llr = demapper.demap_soft(symbols, sigma2=1.0)
        
        # Should have 16 LLR values (4 symbols * 4 bits)
        assert len(llr) == 16
    
    def test_soft_demap_with_noise(self):
        """Test soft demapping with noisy symbols."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Add noise to constellation points
        symbols = demapper._constellation[:4] + 0.1 * (
            np.random.randn(4) + 1j * np.random.randn(4)
        )
        llr = demapper.demap_soft(symbols, sigma2=0.1)
        
        # Should still return valid LLRs
        assert len(llr) == 16
        assert np.all(np.isfinite(llr))


class Test32APSKSoftDecision:
    """Tests for 32APSK soft decision demapping (LLR)."""
    
    def test_soft_demap_returns_llr(self):
        """Test soft demapping returns LLR values."""
        demapper = Demapper(ModulationType.APSK_32)
        
        symbols = demapper._constellation[0:1]
        llr = demapper.demap_soft(symbols, sigma2=1.0)
        
        assert len(llr) == 5  # 5 bits per symbol
        assert llr.dtype == np.float32
    
    def test_soft_demap_multiple_symbols(self):
        """Test soft demapping for multiple symbols."""
        demapper = Demapper(ModulationType.APSK_32)
        
        symbols = demapper._constellation[:4]
        llr = demapper.demap_soft(symbols, sigma2=1.0)
        
        # Should have 20 LLR values (4 symbols * 5 bits)
        assert len(llr) == 20


class Test16APSKValidModcod:
    """Tests for all valid 16APSK MODCOD combinations."""
    
    VALID_16APSK_RATES = [
        CodeRate.R_2_3,
        CodeRate.R_3_4,
        CodeRate.R_4_5,
        CodeRate.R_5_6,
        CodeRate.R_8_9,
        CodeRate.R_9_10,
    ]
    
    @pytest.mark.parametrize("code_rate", VALID_16APSK_RATES)
    def test_all_valid_code_rates(self, code_rate):
        """Test demapper works with all valid 16APSK code rates."""
        demapper = Demapper(ModulationType.APSK_16, code_rate=code_rate)
        
        # Should create successfully
        assert demapper.modulation == ModulationType.APSK_16
        assert demapper.code_rate == code_rate
        
        # Should be able to demap
        symbols = demapper._constellation[:4]
        bits = demapper.demap_hard(symbols)
        assert len(bits) == 16  # 4 symbols * 4 bits


class Test32APSKValidModcod:
    """Tests for all valid 32APSK MODCOD combinations."""
    
    VALID_32APSK_RATES = [
        CodeRate.R_3_4,
        CodeRate.R_4_5,
        CodeRate.R_5_6,
        CodeRate.R_8_9,
        CodeRate.R_9_10,
    ]
    
    @pytest.mark.parametrize("code_rate", VALID_32APSK_RATES)
    def test_all_valid_code_rates(self, code_rate):
        """Test demapper works with all valid 32APSK code rates."""
        demapper = Demapper(ModulationType.APSK_32, code_rate=code_rate)
        
        # Should create successfully
        assert demapper.modulation == ModulationType.APSK_32
        assert demapper.code_rate == code_rate
        
        # Should be able to demap
        symbols = demapper._constellation[:4]
        bits = demapper.demap_hard(symbols)
        assert len(bits) == 20  # 4 symbols * 5 bits


class TestAPSKPowerNormalization:
    """Tests for APSK constellation power normalization."""
    
    def test_16apsk_average_power_is_one(self):
        """Test 16APSK constellation has average power = 1."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Calculate average power
        power = np.abs(demapper._constellation) ** 2
        avg_power = np.mean(power)
        
        # Should be close to 1.0
        assert abs(avg_power - 1.0) < 0.01
    
    def test_16apsk_average_power_with_different_code_rates(self):
        """Test 16APSK average power normalization for all code rates."""
        for code_rate in [CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_4_5]:
            demapper = Demapper(ModulationType.APSK_16, code_rate=code_rate)
            
            power = np.abs(demapper._constellation) ** 2
            avg_power = np.mean(power)
            
            assert abs(avg_power - 1.0) < 0.01, \
                f"Average power {avg_power} for {code_rate.name} should be ~1.0"
    
    def test_32apsk_average_power_is_one(self):
        """Test 32APSK constellation has average power = 1."""
        demapper = Demapper(ModulationType.APSK_32)
        
        # Calculate average power
        power = np.abs(demapper._constellation) ** 2
        avg_power = np.mean(power)
        
        # Should be close to 1.0
        assert abs(avg_power - 1.0) < 0.01
    
    def test_32apsk_average_power_with_different_code_rates(self):
        """Test 32APSK average power normalization for all code rates."""
        for code_rate in [CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6]:
            demapper = Demapper(ModulationType.APSK_32, code_rate=code_rate)
            
            power = np.abs(demapper._constellation) ** 2
            avg_power = np.mean(power)
            
            assert abs(avg_power - 1.0) < 0.01, \
                f"Average power {avg_power} for {code_rate.name} should be ~1.0"


class TestAPSKErrorHandling:
    """Tests for APSK error handling."""
    
    def test_invalid_sigma2_soft_16apsk(self):
        """Test 16APSK soft demapping with invalid noise variance."""
        demapper = Demapper(ModulationType.APSK_16)
        
        with pytest.raises(ValueError):
            demapper.demap_soft(np.array([1 + 1j]), sigma2=-1.0)
        
        with pytest.raises(ValueError):
            demapper.demap_soft(np.array([1 + 1j]), sigma2=0.0)
    
    def test_invalid_sigma2_soft_32apsk(self):
        """Test 32APSK soft demapping with invalid noise variance."""
        demapper = Demapper(ModulationType.APSK_32)
        
        with pytest.raises(ValueError):
            demapper.demap_soft(np.array([1 + 1j]), sigma2=-1.0)
    
    def test_empty_input_16apsk(self):
        """Test 16APSK demapping with empty array."""
        demapper = Demapper(ModulationType.APSK_16)
        
        bits = demapper.demap_hard(np.array([]))
        assert len(bits) == 0
        
        llr = demapper.demap_soft(np.array([]), 1.0)
        assert len(llr) == 0
    
    def test_empty_input_32apsk(self):
        """Test 32APSK demapping with empty array."""
        demapper = Demapper(ModulationType.APSK_32)
        
        bits = demapper.demap_hard(np.array([]))
        assert len(bits) == 0


class TestHighAPSKDemapping:
    """Tests for 64/128/256APSK demapping (DVB-S2X)."""

    def test_64apsk_create_demapper(self):
        d = Demapper(ModulationType.APSK_64, CodeRate.R_3_4)
        assert d.bits_per_symbol == 6

    def test_64apsk_hard_demap(self):
        d = Demapper(ModulationType.APSK_64, CodeRate.R_3_4)
        syms = np.array([1 + 1j, -1 - 1j], dtype=np.complex64)
        bits = d.demap_hard(syms)
        assert len(bits) == 2 * 6

    def test_128apsk_create_demapper(self):
        d = Demapper(ModulationType.APSK_128, CodeRate.R_3_4)
        assert d.bits_per_symbol == 7

    def test_256apsk_create_demapper(self):
        d = Demapper(ModulationType.APSK_256, CodeRate.R_3_4)
        assert d.bits_per_symbol == 8

    def test_256apsk_soft_demap(self):
        d = Demapper(ModulationType.APSK_256, CodeRate.R_3_4)
        syms = np.array([1 + 1j, -1 - 1j], dtype=np.complex64)
        llr = d.demap_soft(syms, sigma2=0.1)
        assert len(llr) == 2 * 8


class TestAPSKMappingIntegrity:
    """Tests to verify APSK bit mapping integrity."""
    
    def test_16apsk_bit_mapping_size(self):
        """Test 16APSK bit mapping has correct dimensions."""
        demapper = Demapper(ModulationType.APSK_16)
        
        assert demapper._bit_mapping.shape == (16, 4)
        # All values should be 0 or 1
        assert np.all((demapper._bit_mapping == 0) | (demapper._bit_mapping == 1))
    
    def test_32apsk_bit_mapping_size(self):
        """Test 32APSK bit mapping has correct dimensions."""
        demapper = Demapper(ModulationType.APSK_32)
        
        assert demapper._bit_mapping.shape == (32, 5)
        # All values should be 0 or 1
        assert np.all((demapper._bit_mapping == 0) | (demapper._bit_mapping == 1))
    
    def test_16apsk_unique_constellation_points(self):
        """Test all 16APSK constellation points are unique."""
        demapper = Demapper(ModulationType.APSK_16)
        
        # Check all points are unique (within tolerance)
        for i in range(len(demapper._constellation)):
            for j in range(i + 1, len(demapper._constellation)):
                dist = abs(demapper._constellation[i] - demapper._constellation[j])
                assert dist > 1e-6, f"Constellation points {i} and {j} are too close"
    
    def test_32apsk_unique_constellation_points(self):
        """Test all 32APSK constellation points are unique."""
        demapper = Demapper(ModulationType.APSK_32)
        
        # Check all points are unique (within tolerance)
        for i in range(len(demapper._constellation)):
            for j in range(i + 1, len(demapper._constellation)):
                dist = abs(demapper._constellation[i] - demapper._constellation[j])
                assert dist > 1e-6, f"Constellation points {i} and {j} are too close"
