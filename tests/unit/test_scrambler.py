"""Tests for DVB-S2 Scrambler/Descrambler.

Implements tests per DVB-S2 specification:
- Scrambling polynomial: 1 + x^14 + x^18
- Register initialization: all ones
- Scope: FECFRAME bits after LDPC encoding
"""

import numpy as np
import pytest

from dvb_ng.fec.scrambler import Scrambler, Descrambler
from dvb_ng.core.types import DVB_S2_FECFRAME_SHORT, DVB_S2_FECFRAME_NORMAL


class TestScramblerInit:
    """Test scrambler initialization."""

    def test_scrambler_register_initialization(self):
        """Test scrambler register is initialized to all ones."""
        scrambler = Scrambler()
        # Register should be 18 bits, all set to 1
        # Initial value = 0x3FFFF (18 ones)
        assert scrambler.register == 0x3FFFF
        assert scrambler.register.bit_length() <= 18

    def test_descrambler_register_initialization(self):
        """Test descrambler register is initialized to all ones."""
        descrambler = Descrambler()
        assert descrambler.register == 0x3FFFF


class TestScramblerBasic:
    """Test basic scrambling operations."""

    def test_scramble_zeros_not_zero(self):
        """Test that all-zero input produces non-zero output (scrambling works)."""
        scrambler = Scrambler()
        input_bits = np.zeros(100, dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits.copy())

        # Output should not be all zeros
        assert not np.all(output_bits == 0)
        # Output should have mix of 0s and 1s
        assert np.sum(output_bits) > 0
        assert np.sum(output_bits) < len(output_bits)

    def test_scramble_ones_not_ones(self):
        """Test that all-one input doesn't produce all-one output."""
        scrambler = Scrambler()
        input_bits = np.ones(100, dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits.copy())

        # Output should not be all ones
        assert not np.all(output_bits == 1)
        # Output should have mix of 0s and 1s
        assert np.sum(output_bits) > 0
        assert np.sum(output_bits) < len(output_bits)

    def test_scramble_bit_length(self):
        """Test scrambler processes exactly the input length."""
        scrambler = Scrambler()

        for length in [1, 10, 100, 1000, 16200, 64800]:
            input_bits = np.random.randint(0, 2, size=length, dtype=np.uint8)
            output_bits = scrambler.scramble(input_bits.copy())
            assert len(output_bits) == length


class TestScramblerDescramblerRoundTrip:
    """Test that scrambling then descrambling recovers original data."""

    def test_round_trip_random_data(self):
        """Test scramble -> descramble recovers random data."""
        for length in [100, 1000, 16200, 64800]:
            original = np.random.randint(0, 2, size=length, dtype=np.uint8)

            scrambler = Scrambler()
            scrambled = scrambler.scramble(original.copy())

            descrambler = Descrambler()
            recovered = descrambler.descramble(scrambled.copy())

            np.testing.assert_array_equal(original, recovered)

    def test_round_trip_all_zeros(self):
        """Test scramble -> descramble recovers all zeros."""
        original = np.zeros(1000, dtype=np.uint8)

        scrambler = Scrambler()
        scrambled = scrambler.scramble(original.copy())

        descrambler = Descrambler()
        recovered = descrambler.descramble(scrambled.copy())

        np.testing.assert_array_equal(original, recovered)

    def test_round_trip_all_ones(self):
        """Test scramble -> descramble recovers all ones."""
        original = np.ones(1000, dtype=np.uint8)

        scrambler = Scrambler()
        scrambled = scrambler.scramble(original.copy())

        descrambler = Descrambler()
        recovered = descrambler.descramble(scrambled.copy())

        np.testing.assert_array_equal(original, recovered)

    def test_round_trip_alternating(self):
        """Test scramble -> descramble recovers alternating pattern."""
        original = np.array([0, 1] * 500, dtype=np.uint8)

        scrambler = Scrambler()
        scrambled = scrambler.scramble(original.copy())

        descrambler = Descrambler()
        recovered = descrambler.descramble(scrambled.copy())

        np.testing.assert_array_equal(original, recovered)


class TestScramblerFrameLengths:
    """Test scrambler with DVB-S2 FECFRAME lengths."""

    def test_short_frame_scrambling(self):
        """Test scrambling of short FECFRAME (16200 bits)."""
        original = np.random.randint(0, 2, size=DVB_S2_FECFRAME_SHORT, dtype=np.uint8)

        scrambler = Scrambler()
        scrambled = scrambler.scramble(original.copy())

        assert len(scrambled) == DVB_S2_FECFRAME_SHORT
        # Should not be identical to input
        assert not np.array_equal(original, scrambled)

        descrambler = Descrambler()
        recovered = descrambler.descramble(scrambled.copy())

        np.testing.assert_array_equal(original, recovered)

    def test_normal_frame_scrambling(self):
        """Test scrambling of normal FECFRAME (64800 bits)."""
        original = np.random.randint(0, 2, size=DVB_S2_FECFRAME_NORMAL, dtype=np.uint8)

        scrambler = Scrambler()
        scrambled = scrambler.scramble(original.copy())

        assert len(scrambled) == DVB_S2_FECFRAME_NORMAL
        # Should not be identical to input
        assert not np.array_equal(original, scrambled)

        descrambler = Descrambler()
        recovered = descrambler.descramble(scrambled.copy())

        np.testing.assert_array_equal(original, recovered)


class TestScramblerProperties:
    """Test scrambler statistical properties."""

    def test_scrambled_distribution(self):
        """Test that scrambled output has approximately 50% ones."""
        scrambler = Scrambler()
        input_bits = np.zeros(10000, dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits)

        # Should be approximately 50% ones (pseudo-random)
        ones_ratio = np.sum(output_bits) / len(output_bits)
        assert 0.45 < ones_ratio < 0.55, f"Ones ratio {ones_ratio} is not close to 0.5"

    def test_scrambled_randomness(self):
        """Test that scrambled output appears random (no long runs)."""
        scrambler = Scrambler()
        input_bits = np.zeros(10000, dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits)

        # Check for runs of same bit
        max_run_length = 0
        current_run = 1

        for i in range(1, len(output_bits)):
            if output_bits[i] == output_bits[i - 1]:
                current_run += 1
                max_run_length = max(max_run_length, current_run)
            else:
                current_run = 1

        # For random data, runs longer than ~20 should be very rare
        assert max_run_length < 30, f"Max run length {max_run_length} is too long for random data"


class TestScramblerReferenceVectors:
    """Test against known reference vectors if available."""

    def test_reference_vector_first_32_bits(self):
        """Test first 32 bits of scrambling sequence.

        With initial register 0x3FFFF (18 ones), the first few output bits
        can be pre-calculated based on the polynomial 1 + x^14 + x^18.
        """
        scrambler = Scrambler()
        input_bits = np.zeros(32, dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits)

        # The scrambling sequence is: output = input XOR scrambling_bit
        # where scrambling_bit is register[0] XOR register[14] XOR register[17]
        # For all-zero input, output equals the scrambling sequence

        # With all-ones register, first output bit is:
        # bit 0 XOR bit 14 XOR bit 17 = 1 XOR 1 XOR 1 = 1
        assert output_bits[0] == 1

        # Register then shifts: new_bit = bit 0 XOR bit 14 = 1 XOR 1 = 0
        # So next state bit 0 will be 0

        # Just verify we get non-zero, non-trivial output
        assert np.sum(output_bits) > 5  # Should have several ones
        assert np.sum(output_bits) < 27  # Should have several zeros

    def test_scrambling_sequence_consistency(self):
        """Test that same input produces same scrambled output."""
        input_bits = np.array([0, 0, 1, 1, 0, 1, 0, 1] * 100, dtype=np.uint8)

        scrambler1 = Scrambler()
        output1 = scrambler1.scramble(input_bits.copy())

        scrambler2 = Scrambler()
        output2 = scrambler2.scramble(input_bits.copy())

        np.testing.assert_array_equal(output1, output2)


class TestScramblerInputValidation:
    """Test input validation."""

    def test_empty_input(self):
        """Test handling of empty input."""
        scrambler = Scrambler()
        input_bits = np.array([], dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits)
        assert len(output_bits) == 0

    def test_single_bit(self):
        """Test scrambling of single bit."""
        scrambler = Scrambler()
        input_bits = np.array([0], dtype=np.uint8)
        output_bits = scrambler.scramble(input_bits)
        assert len(output_bits) == 1
        # With all-ones register, output should be 1 (0 XOR 1)
        assert output_bits[0] == 1

    def test_invalid_input_type(self):
        """Test handling of invalid input type."""
        scrambler = Scrambler()
        with pytest.raises((TypeError, ValueError)):
            scrambler.scramble([0, 1, 0, 1])  # List instead of numpy array

    def test_invalid_input_values(self):
        """Test handling of invalid input values (not 0 or 1)."""
        scrambler = Scrambler()
        with pytest.raises(ValueError):
            invalid_input = np.array([0, 1, 2, 3], dtype=np.uint8)
            scrambler.scramble(invalid_input)
