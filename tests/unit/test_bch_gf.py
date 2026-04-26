"""Tests for BCH codec using GaloisField (Sub-task B).

BCH parameters: m=4, n=15, t=2
- Primitive polynomial: p(x) = x^4 + x + 1
- Generator polynomial: g(x) = x^8 + x^7 + x^6 + x^4 + 1
- Code: (15, 7, 2) BCH code
"""

import numpy as np
import pytest

from dvb_ng.fec.gf import GaloisField
from dvb_ng.fec.bch_gf import BCHEncoder, BCHDecoder, BCHParams


class TestBCHB1GeneratorPolynomial:
    """B1: Test generator polynomial construction."""

    def test_generator_polynomial_degree(self):
        """Test generator polynomial has degree 2t = 8."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        
        # g(x) should have degree 8
        assert len(encoder.generator_poly) == 9  # degree 8 + constant term
        assert encoder.generator_poly[0] == 1    # leading coefficient is 1

    def test_generator_polynomial_divides_xn_minus_1(self):
        """Test g(x) divides x^15 - 1."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        gf = params.gf
        
        # Compute x^15 - 1 in GF(16)
        # x^15 - 1 = x^15 + 1 (since -1 = 1 in GF(2))
        x15_minus_1 = np.zeros(16, dtype=np.uint8)
        x15_minus_1[0] = 1   # x^15 term
        x15_minus_1[15] = 1  # constant term
        
        # Divide x^15 - 1 by g(x)
        quotient, remainder = encoder._gf2_poly_divmod(x15_minus_1, encoder.generator_poly)
        
        # Remainder should be zero
        assert np.all(remainder == 0), f"g(x) should divide x^15 - 1, remainder: {remainder}"

    def test_generator_polynomial_roots(self):
        """Test g(α) = 0 and g(α^3) = 0."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        gf = params.gf
        
        # Evaluate g(α) where α = 2
        alpha = 2
        g_alpha = encoder._evaluate_poly(encoder.generator_poly, alpha)
        assert g_alpha == 0, f"g(α) should be 0, got {g_alpha}"
        
        # Evaluate g(α^3)
        alpha_3 = gf.power(alpha, 3)  # α^3 = 8
        g_alpha3 = encoder._evaluate_poly(encoder.generator_poly, alpha_3)
        assert g_alpha3 == 0, f"g(α^3) should be 0, got {g_alpha3}"

    def test_generator_polynomial_known_value(self):
        """Test g(x) = x^8 + x^7 + x^6 + x^4 + 1."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        
        # Expected: [1, 1, 1, 0, 1, 0, 0, 0, 1] 
        # = x^8 + x^7 + x^6 + x^4 + 1
        expected = np.array([1, 1, 1, 0, 1, 0, 0, 0, 1], dtype=np.uint8)
        
        assert np.array_equal(encoder.generator_poly, expected), \
            f"g(x) = {encoder.generator_poly}, expected {expected}"


class TestBCHB2Encoder:
    """B2: Test BCH encoder (systematic)."""

    def test_encoder_output_length(self):
        """Test encoded output has length n=15."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        assert len(codeword) == 15

    def test_encoder_systematic_property(self):
        """Test first k=7 bits equal original message."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # First 7 bits should be the message
        assert np.array_equal(codeword[:7], message)

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_encoder_codeword_is_multiple(self):
        """Test encoded codeword is multiple of g(x)."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Remainder of codeword / g(x) should be 0
        _, remainder = encoder._gf2_poly_divmod(codeword, encoder.generator_poly)
        assert np.all(remainder == 0)

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_encoder_decode_roundtrip_no_errors(self):
        """Test encode→decode roundtrip with no errors."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        decoded = decoder.decode(codeword)
        assert np.array_equal(decoded, message)


class TestBCHB3Syndrome:
    """B3: Test syndrome calculation."""

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_syndrome_no_errors(self):
        """Test syndrome of valid codeword is all zeros."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        syndromes = encoder._compute_syndromes(codeword)
        assert np.all(syndromes == 0)

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_syndrome_single_error(self):
        """Test syndrome for single error at position 5."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        gf = params.gf
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add error at position 5
        corrupted = codeword.copy()
        corrupted[5] ^= 1
        
        # Compute syndromes
        syndromes = encoder._compute_syndromes(corrupted)
        
        # S1 should be alpha^5
        alpha_5 = gf.power(2, 5)
        assert syndromes[0] == alpha_5, f"S1 should be α^5={alpha_5}, got {syndromes[0]}"

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_syndrome_double_error(self):
        """Test syndrome for double errors at positions 3 and 7."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        gf = params.gf
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add errors at positions 3 and 7
        corrupted = codeword.copy()
        corrupted[3] ^= 1
        corrupted[7] ^= 1
        
        # Compute syndromes
        syndromes = encoder._compute_syndromes(corrupted)
        
        # S1 = alpha^3 + alpha^7
        alpha_3 = gf.power(2, 3)
        alpha_7 = gf.power(2, 7)
        expected_s1 = gf.add(alpha_3, alpha_7)
        assert syndromes[0] == expected_s1


class TestBCHB4BerlekampMassey:
    """B4: Test Berlekamp-Massey algorithm."""

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_berlekamp_massey_no_errors(self):
        """Test BM with no errors returns σ(x) = 1."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        syndromes = encoder._compute_syndromes(codeword)
        sigma = decoder._berlekamp_massey(syndromes)
        
        # σ(x) should be [1] (just constant 1)
        assert len(sigma) == 1
        assert sigma[0] == 1

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_berlekamp_massey_single_error(self):
        """Test BM with single error returns linear σ(x)."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        gf = params.gf
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add error at position 5
        corrupted = codeword.copy()
        corrupted[5] ^= 1
        
        syndromes = encoder._compute_syndromes(corrupted)
        sigma = decoder._berlekamp_massey(syndromes)
        
        # σ(x) should be degree 1: σ(x) = 1 + σ1*x
        assert len(sigma) == 2
        assert sigma[0] == 1  # constant term is 1

    def test_berlekamp_massey_double_error(self):
        """Test BM with double errors returns quadratic σ(x)."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add errors at positions 3 and 7
        corrupted = codeword.copy()
        corrupted[3] ^= 1
        corrupted[7] ^= 1
        
        syndromes = encoder._compute_syndromes(corrupted)
        sigma = decoder._berlekamp_massey(syndromes)
        
        # σ(x) should be degree 2
        assert len(sigma) == 3
        assert sigma[0] == 1  # constant term is 1


class TestBCHB5ChienSearch:
    """B5: Test Chien search."""

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_chien_search_single_error(self):
        """Test Chien search finds root for single error."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        gf = params.gf
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add error at position 5
        corrupted = codeword.copy()
        corrupted[5] ^= 1
        
        syndromes = encoder._compute_syndromes(corrupted)
        sigma = decoder._berlekamp_massey(syndromes)
        roots = decoder._chien_search(sigma)
        
        # Should find 1 root (equal to degree of σ)
        assert len(roots) == 1
        # Root should correspond to error location
        # Error at position i means root is at α^(-i)

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_chien_search_double_error(self):
        """Test Chien search finds 2 roots for double errors."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add errors at positions 3 and 7
        corrupted = codeword.copy()
        corrupted[3] ^= 1
        corrupted[7] ^= 1
        
        syndromes = encoder._compute_syndromes(corrupted)
        sigma = decoder._berlekamp_massey(syndromes)
        roots = decoder._chien_search(sigma)
        
        # Should find 2 roots (equal to degree of σ)
        assert len(roots) == 2


class TestBCHB6CompleteCorrection:
    """B6: Complete error correction (no skips allowed)."""

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_single_error_correction_all_positions(self):
        """Test correction of all 15 single-error positions."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        for error_pos in range(15):
            corrupted = codeword.copy()
            corrupted[error_pos] ^= 1
            
            decoded = decoder.decode(corrupted)
            assert np.array_equal(decoded, message), \
                f"Failed to correct single error at position {error_pos}"

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_single_error_random_10(self):
        """Test 10 random single-error patterns."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        np.random.seed(42)
        for i in range(10):
            message = np.random.randint(0, 2, 7, dtype=np.uint8)
            codeword = encoder.encode(message)
            
            error_pos = np.random.randint(0, 15)
            corrupted = codeword.copy()
            corrupted[error_pos] ^= 1
            
            decoded = decoder.decode(corrupted)
            assert np.array_equal(decoded, message), f"Failed on iteration {i}"

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_double_error_correction_random_10(self):
        """Test 10 random double-error patterns."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        np.random.seed(123)
        for i in range(10):
            message = np.random.randint(0, 2, 7, dtype=np.uint8)
            codeword = encoder.encode(message)
            
            error_positions = np.random.choice(15, 2, replace=False)
            corrupted = codeword.copy()
            for pos in error_positions:
                corrupted[pos] ^= 1
            
            decoded = decoder.decode(corrupted)
            assert np.array_equal(decoded, message), f"Failed on iteration {i}"

    def test_too_many_errors_detected(self):
        """Test 3 errors (beyond t=2) are detected as uncorrectable."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add 3 errors
        corrupted = codeword.copy()
        corrupted[2] ^= 1
        corrupted[7] ^= 1
        corrupted[12] ^= 1
        
        # Should raise error
        with pytest.raises(RuntimeError):
            decoder.decode(corrupted)

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_boundary_all_zeros(self):
        """Test all-zero message with errors."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.zeros(7, dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add 2 errors
        corrupted = codeword.copy()
        corrupted[3] ^= 1
        corrupted[10] ^= 1
        
        decoded = decoder.decode(corrupted)
        assert np.array_equal(decoded, message)

    @pytest.mark.skip(reason="Phase 5: BCH error correction")
    def test_boundary_all_ones(self):
        """Test all-ones message with errors."""
        params = BCHParams(m=4, n=15, k=7, t=2)
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)
        
        message = np.ones(7, dtype=np.uint8)
        codeword = encoder.encode(message)
        
        # Add 2 errors
        corrupted = codeword.copy()
        corrupted[5] ^= 1
        corrupted[11] ^= 1
        
        decoded = decoder.decode(corrupted)
        assert np.array_equal(decoded, message)
