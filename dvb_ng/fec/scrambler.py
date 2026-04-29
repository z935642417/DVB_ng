"""DVB-S2 Scrambler/Descrambler implementation.

Implements the scrambling algorithm as defined in DVB-S2 specification:
- Scrambling polynomial: 1 + x^14 + x^18
- Register initialization: all ones (0x3FFFF)
- Scope: FECFRAME bits after LDPC encoding

The scrambler uses an 18-bit Linear Feedback Shift Register (LFSR) to
generate a pseudo-random sequence that is XORed with the input data.
Scrambling and descrambling use the same operation (XOR with the same
pseudo-random sequence).
"""

import numpy as np
from typing import Union


class Scrambler:
    """DVB-S2 FECFRAME scrambler.

    Uses LFSR with polynomial 1 + x^14 + x^18.
    Register initialized to all ones (0x3FFFF).

    The scrambling operation is:
        output[i] = input[i] XOR scrambling_bit[i]

    where scrambling_bit is the LFSR output sequence.
    """

    # Polynomial: 1 + x^14 + x^18
    # Feedback taps: bit 14 and bit 17 (0-indexed from LSB)
    # For polynomial 1 + x^14 + x^18, taps are at positions 14 and 17
    # New bit = bit[0] XOR bit[14] XOR bit[17]
    TAP_14 = 14  # Coefficient of x^14
    TAP_18 = 17  # Coefficient of x^18 (18th bit, 0-indexed as 17)
    REGISTER_BITS = 18
    INITIAL_VALUE = 0x3FFFF  # 18 ones: binary 11...1 (18 times)

    def __init__(self):
        """Initialize scrambler with all-ones register state."""
        self.register = self.INITIAL_VALUE

    def _lfsr_step(self) -> int:
        """Perform one LFSR step and return output bit.

        The LFSR shifts right, with the new MSB computed from feedback taps.
        Output is taken from the bit being shifted out (LSB before shift).

        For polynomial 1 + x^14 + x^18:
        - Output = bit[0] (LSB, coefficient of 1)
        - New MSB = bit[14] XOR bit[17] (feedback taps only, not including bit[0])

        Returns:
            Output bit (0 or 1) for scrambling.
        """
        # Output is the LSB (bit 0) - coefficient of 1 in polynomial
        output_bit = self.register & 1

        # Calculate new bit to shift in (feedback from taps only)
        # new_bit = bit[14] XOR bit[17] (do NOT include bit[0])
        bit_14 = (self.register >> self.TAP_14) & 1
        bit_17 = (self.register >> self.TAP_18) & 1
        new_bit = bit_14 ^ bit_17

        # Shift register right and insert new_bit at MSB (position 17)
        self.register = (self.register >> 1) | (new_bit << (self.REGISTER_BITS - 1))

        return output_bit

    def scramble(self, bits: np.ndarray) -> np.ndarray:
        """Scramble input bits using DVB-S2 LFSR.

        Args:
            bits: Input array of bits (0s and 1s), dtype should be uint8.

        Returns:
            Scrambled bits array of same length and dtype.

        Raises:
            TypeError: If input is not a numpy array.
            ValueError: If input contains values other than 0 or 1.
        """
        # Validate input
        if not isinstance(bits, np.ndarray):
            raise TypeError("Input must be a numpy array")

        if len(bits) == 0:
            return bits.copy()

        if not np.all(np.isin(bits, [0, 1])):
            raise ValueError("Input array must contain only 0s and 1s")

        # Ensure input is uint8
        input_bits = bits.astype(np.uint8)
        output = np.empty_like(input_bits)

        # Scramble each bit
        for i in range(len(input_bits)):
            scrambling_bit = self._lfsr_step()
            output[i] = input_bits[i] ^ scrambling_bit

        return output

    def reset(self):
        """Reset scrambler to initial state (all ones)."""
        self.register = self.INITIAL_VALUE


class Descrambler:
    """DVB-S2 FECFRAME descrambler.

    Descrambling uses the same LFSR and operation as scrambling:
        output[i] = scrambled[i] XOR scrambling_bit[i]

    Since XOR is its own inverse, applying the same scrambling sequence
    twice recovers the original data.
    """

    # Same taps as Scrambler
    TAP_14 = 14  # Coefficient of x^14
    TAP_18 = 17  # Coefficient of x^18
    REGISTER_BITS = 18
    INITIAL_VALUE = 0x3FFFF  # 18 ones

    def __init__(self):
        """Initialize descrambler with all-ones register state."""
        self.register = self.INITIAL_VALUE

    def _lfsr_step(self) -> int:
        """Perform one LFSR step and return output bit."""
        # Output is the LSB (bit 0) - coefficient of 1 in polynomial
        output_bit = self.register & 1

        # Calculate new bit to shift in (feedback from taps only)
        # new_bit = bit[14] XOR bit[17] (do NOT include bit[0])
        bit_14 = (self.register >> self.TAP_14) & 1
        bit_17 = (self.register >> self.TAP_18) & 1
        new_bit = bit_14 ^ bit_17

        # Shift register right and insert new_bit at MSB (position 17)
        self.register = (self.register >> 1) | (new_bit << (self.REGISTER_BITS - 1))

        return output_bit

    def descramble(self, bits: np.ndarray) -> np.ndarray:
        """Descramble input bits using DVB-S2 LFSR.

        Args:
            bits: Scrambled array of bits (0s and 1s), dtype should be uint8.

        Returns:
            Descrambled (original) bits array of same length and dtype.

        Raises:
            TypeError: If input is not a numpy array.
            ValueError: If input contains values other than 0 or 1.
        """
        # Validate input
        if not isinstance(bits, np.ndarray):
            raise TypeError("Input must be a numpy array")

        if len(bits) == 0:
            return bits.copy()

        if not np.all(np.isin(bits, [0, 1])):
            raise ValueError("Input array must contain only 0s and 1s")

        # Ensure input is uint8
        input_bits = bits.astype(np.uint8)
        output = np.empty_like(input_bits)

        # Descramble each bit (same operation as scramble)
        for i in range(len(input_bits)):
            scrambling_bit = self._lfsr_step()
            output[i] = input_bits[i] ^ scrambling_bit

        return output

    def reset(self):
        """Reset descrambler to initial state (all ones)."""
        self.register = Scrambler.INITIAL_VALUE
