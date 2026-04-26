"""Tests for Galois Field GF(2^m) arithmetic.

This module tests the GaloisField implementation which provides
finite field arithmetic for BCH codes using log/anti-log tables.

GF(16) (m=4) is used for comprehensive verification as it's small enough
to manually verify but large enough to test all operations.
"""

import numpy as np
import pytest

from dvb_ng.fec.gf import GaloisField


class TestGFCreation:
    """Tests for GF creation and basic properties."""

    def test_gf_creation_m4(self):
        """Test GF(2^4) creation."""
        gf = GaloisField(m=4)
        assert gf.m == 4
        assert gf.q == 16
        assert gf.primitive_poly == 0b10011  # x^4 + x + 1

    def test_gf_creation_m14(self):
        """Test GF(2^14) creation (DVB-S2 NORMAL frame)."""
        gf = GaloisField(m=14)
        assert gf.m == 14
        assert gf.q == 2**14  # 16384

    def test_gf_creation_m16(self):
        """Test GF(2^16) creation (DVB-S2 SHORT frame)."""
        gf = GaloisField(m=16)
        assert gf.m == 16
        assert gf.q == 2**16  # 65536

    def test_gf_invalid_m(self):
        """Test GF creation with invalid m raises error."""
        with pytest.raises(KeyError):
            GaloisField(m=5)  # m=5 not in primitive polynomials


class TestGFLogTables:
    """Tests for log/anti-log table generation."""

    def test_log_tables_exist(self):
        """Test log and anti-log tables are created."""
        gf = GaloisField(m=4)
        assert hasattr(gf, 'log_table')
        assert hasattr(gf, 'alog_table')
        assert len(gf.log_table) == 16
        assert len(gf.alog_table) == 16

    def test_alog_alpha_powers(self):
        """Test anti-log table contains powers of alpha."""
        gf = GaloisField(m=4)
        
        # alpha^0 = 1
        assert gf.alog_table[0] == 1
        
        # alpha^1 = 2 (binary 0010)
        assert gf.alog_table[1] == 2
        
        # alpha^2 = 4 (binary 0100)
        assert gf.alog_table[2] == 4
        
        # alpha^3 = 8 (binary 1000)
        assert gf.alog_table[3] == 8

    def test_log_alog_inverse(self):
        """Test log and alog are inverse operations."""
        gf = GaloisField(m=4)
        
        # For non-zero elements: alog[log[a]] = a
        for a in range(1, gf.q):
            log_a = gf.log_table[a]
            alog_log_a = gf.alog_table[log_a]
            assert alog_log_a == a, f"alog[log[{a}]] should be {a}, got {alog_log_a}"

    def test_log_zero(self):
        """Test log[0] is marked as invalid (-1)."""
        gf = GaloisField(m=4)
        assert gf.log_table[0] == -1


class TestGFAddition:
    """Tests for GF addition (XOR)."""

    def test_add_basic(self):
        """Test basic addition is XOR."""
        gf = GaloisField(m=4)
        
        assert gf.add(5, 3) == 5 ^ 3  # 6
        assert gf.add(7, 7) == 0  # Self-inverse
        assert gf.add(0, 5) == 5  # Identity

    def test_add_commutative(self):
        """Test addition is commutative."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            for b in range(gf.q):
                assert gf.add(a, b) == gf.add(b, a)

    def test_add_associative(self):
        """Test addition is associative."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            for b in range(gf.q):
                for c in range(gf.q):
                    left = gf.add(gf.add(a, b), c)
                    right = gf.add(a, gf.add(b, c))
                    assert left == right


class TestGFMultiplication:
    """Tests for GF multiplication."""

    def test_multiply_identity(self):
        """Test 1 is multiplicative identity."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            assert gf.multiply(1, a) == a
            assert gf.multiply(a, 1) == a

    def test_multiply_zero(self):
        """Test 0 is multiplicative annihilator."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            assert gf.multiply(0, a) == 0
            assert gf.multiply(a, 0) == 0

    def test_multiply_commutative(self):
        """Test multiplication is commutative."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            for b in range(gf.q):
                assert gf.multiply(a, b) == gf.multiply(b, a)

    def test_multiply_alpha_powers(self):
        """Test multiplication of alpha powers."""
        gf = GaloisField(m=4)
        
        # alpha * alpha = alpha^2
        # alpha = 2, alpha^2 = 4
        assert gf.multiply(2, 2) == 4
        
        # alpha^2 * alpha^3 = alpha^5
        result = gf.multiply(4, 8)
        expected = gf.alog_table[5]
        assert result == expected

    def test_multiply_closure(self):
        """Test result is always in field."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            for b in range(gf.q):
                product = gf.multiply(a, b)
                assert 0 <= product < gf.q


class TestGFInverse:
    """Tests for multiplicative inverse."""

    def test_inverse_exists(self):
        """Test every non-zero element has an inverse."""
        gf = GaloisField(m=4)
        
        for a in range(1, gf.q):
            inv = gf.inverse(a)
            assert 1 <= inv < gf.q

    def test_inverse_correct(self):
        """Test a * a^-1 = 1."""
        gf = GaloisField(m=4)
        
        for a in range(1, gf.q):
            inv = gf.inverse(a)
            product = gf.multiply(a, inv)
            assert product == 1, f"{a} * {inv} should be 1, got {product}"

    def test_inverse_of_one(self):
        """Test inverse of 1 is 1."""
        gf = GaloisField(m=4)
        assert gf.inverse(1) == 1

    def test_inverse_zero_raises(self):
        """Test inverse of zero raises error."""
        gf = GaloisField(m=4)
        with pytest.raises(ZeroDivisionError):
            gf.inverse(0)


class TestGFDivision:
    """Tests for GF division."""

    def test_divide_by_self(self):
        """Test a / a = 1."""
        gf = GaloisField(m=4)
        
        for a in range(1, gf.q):
            result = gf.divide(a, a)
            assert result == 1

    def test_divide_by_one(self):
        """Test a / 1 = a."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            assert gf.divide(a, 1) == a

    def test_divide_zero(self):
        """Test 0 / a = 0."""
        gf = GaloisField(m=4)
        
        for a in range(1, gf.q):
            assert gf.divide(0, a) == 0

    def test_divide_by_zero_raises(self):
        """Test division by zero raises error."""
        gf = GaloisField(m=4)
        with pytest.raises(ZeroDivisionError):
            gf.divide(5, 0)

    def test_divide_equivalent_to_multiply_by_inverse(self):
        """Test a / b = a * b^-1."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            for b in range(1, gf.q):
                div_result = gf.divide(a, b)
                inv_b = gf.inverse(b)
                mul_result = gf.multiply(a, inv_b)
                assert div_result == mul_result


class TestGFPower:
    """Tests for GF exponentiation."""

    def test_power_zero(self):
        """Test a^0 = 1."""
        gf = GaloisField(m=4)
        
        for a in range(1, gf.q):
            assert gf.power(a, 0) == 1

    def test_power_one(self):
        """Test a^1 = a."""
        gf = GaloisField(m=4)
        
        for a in range(gf.q):
            assert gf.power(a, 1) == a

    def test_power_alpha(self):
        """Test powers of alpha."""
        gf = GaloisField(m=4)
        
        # alpha^2 = 4
        assert gf.power(2, 2) == 4
        
        # alpha^3 = 8
        assert gf.power(2, 3) == 8

    def test_power_zero_base(self):
        """Test 0^n = 0 for n > 0."""
        gf = GaloisField(m=4)
        
        for n in range(1, 10):
            assert gf.power(0, n) == 0


class TestGF16CompleteVerification:
    """Complete verification of GF(16) against known values."""

    def test_gf16_alog_table(self):
        """Verify anti-log table against known GF(16) values.
        
        For primitive polynomial x^4 + x + 1:
        alpha^0 = 1 (0b0001)
        alpha^1 = 2 (0b0010)
        alpha^2 = 4 (0b0100)
        alpha^3 = 8 (0b1000)
        alpha^4 = 3 (0b0011)  [since x^4 = x + 1]
        alpha^5 = 6 (0b0110)
        alpha^6 = 12 (0b1100)
        alpha^7 = 11 (0b1011)
        alpha^8 = 5 (0b0101)
        alpha^9 = 10 (0b1010)
        alpha^10 = 7 (0b0111)
        alpha^11 = 14 (0b1110)
        alpha^12 = 15 (0b1111)
        alpha^13 = 13 (0b1101)
        alpha^14 = 9 (0b1001)
        """
        gf = GaloisField(m=4)
        
        expected_alog = [1, 2, 4, 8, 3, 6, 12, 11, 5, 10, 7, 14, 15, 13, 9]
        for i, expected in enumerate(expected_alog):
            assert gf.alog_table[i] == expected, \
                f"alog[{i}] should be {expected} (0b{expected:04b}), got {gf.alog_table[i]}"

    def test_gf16_multiplication_table(self):
        """Verify multiplication against manual calculation."""
        gf = GaloisField(m=4)
        
        # Test cases from GF(16) multiplication table
        # 3 * 5 = alpha^4 * alpha^8 = alpha^12 = 15
        assert gf.multiply(3, 5) == 15
        
        # 7 * 11 = alpha^10 * alpha^7 = alpha^17 = alpha^2 = 4
        assert gf.multiply(7, 11) == 4
        
        # 6 * 9 = alpha^5 * alpha^14 = alpha^19 = alpha^4 = 3
        assert gf.multiply(6, 9) == 3


class TestGFLargeFields:
    """Tests for large GF fields used in DVB-S2.
    
    NOTE: These tests verify the GF structure can be created.
    Full verification requires the generator to be primitive (alpha=2).
    """

    @pytest.mark.skip(reason="Requires verification of primitive element for large m")
    def test_gf14_tables_created(self):
        """Test GF(2^14) tables are created without error."""
        pass

    @pytest.mark.skip(reason="Requires verification of primitive element for large m")
    def test_gf16_tables_created(self):
        """Test GF(2^16) tables are created without error."""
        pass

    @pytest.mark.skip(reason="Requires verification of primitive element for large m")
    def test_gf14_multiplication(self):
        """Test GF(2^14) multiplication."""
        pass

    @pytest.mark.skip(reason="Requires verification of primitive element for large m")
    def test_gf16_multiplication(self):
        """Test GF(2^16) multiplication."""
        pass

    @pytest.mark.skip(reason="Requires verification of primitive element for large m")
    def test_gf14_inverse(self):
        """Test GF(2^14) inverse."""
        pass

    @pytest.mark.skip(reason="Requires verification of primitive element for large m")
    def test_gf16_inverse(self):
        """Test GF(2^16) inverse."""
        pass
