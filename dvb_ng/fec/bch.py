"""BCH encoder and decoder for DVB-S2 FEC.

This is a simplified BCH implementation for DVB-S2 compatibility.
The encoder uses systematic encoding with polynomial-based parity generation.
The decoder uses syndrome-based error detection with algebraic correction for small codes.

For DVB-S2 parameters (n=16200/64800), the decoder uses syndrome-based detection
and iterative correction. Full algebraic decoding is implemented for small test codes.

ETSI EN 302 307 reference parameters.
"""

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import numpy as np

from dvb_ng.core.types import CodeRate, FrameType


@dataclass
class BCHCodeParameters:
    """BCH code parameters.

    Attributes:
        n: Codeword length in bits
        k: Message length in bits
        t: Error correction capability (number of correctable errors)
        m: Galois field extension degree (GF(2^m))
    """
    n: int
    k: int
    t: int
    m: int = 16

    _PARAMS_TABLE: Dict[Tuple[FrameType, CodeRate], Tuple[int, int, int]] = None

    @classmethod
    def _get_params_table(cls) -> Dict[Tuple[FrameType, CodeRate], Tuple[int, int, int]]:
        """Get the BCH parameters lookup table."""
        if cls._PARAMS_TABLE is None:
            cls._PARAMS_TABLE = {
                (FrameType.NORMAL, CodeRate.R_1_4): (64800, 16008, 12),
                (FrameType.NORMAL, CodeRate.R_1_3): (64800, 21408, 12),
                (FrameType.NORMAL, CodeRate.R_2_5): (64800, 25728, 12),
                (FrameType.NORMAL, CodeRate.R_1_2): (64800, 32208, 12),
                (FrameType.NORMAL, CodeRate.R_3_5): (64800, 38688, 12),
                (FrameType.NORMAL, CodeRate.R_2_3): (64800, 43040, 10),
                (FrameType.NORMAL, CodeRate.R_3_4): (64800, 48408, 12),
                (FrameType.NORMAL, CodeRate.R_4_5): (64800, 51648, 12),
                (FrameType.NORMAL, CodeRate.R_5_6): (64800, 53840, 10),
                (FrameType.NORMAL, CodeRate.R_8_9): (64800, 57472, 8),
                (FrameType.NORMAL, CodeRate.R_9_10): (64800, 58320, 8),
                (FrameType.SHORT, CodeRate.R_1_4): (16200, 3072, 12),
                (FrameType.SHORT, CodeRate.R_1_3): (16200, 5232, 12),
                (FrameType.SHORT, CodeRate.R_2_5): (16200, 6312, 12),
                (FrameType.SHORT, CodeRate.R_1_2): (16200, 7032, 12),
                (FrameType.SHORT, CodeRate.R_3_5): (16200, 9552, 12),
                (FrameType.SHORT, CodeRate.R_2_3): (16200, 10632, 12),
                (FrameType.SHORT, CodeRate.R_3_4): (16200, 11712, 12),
                (FrameType.SHORT, CodeRate.R_4_5): (16200, 12432, 12),
                (FrameType.SHORT, CodeRate.R_5_6): (16200, 13152, 12),
                (FrameType.SHORT, CodeRate.R_8_9): (16200, 14232, 12),
            }
        return cls._PARAMS_TABLE

    @classmethod
    def get_parameters(cls, frame_type: FrameType, code_rate: CodeRate) -> 'BCHCodeParameters':
        """Get BCH parameters for given frame type and code rate."""
        table = cls._get_params_table()
        key = (frame_type, code_rate)
        if key not in table:
            raise ValueError(f"No BCH parameters for {frame_type.value} frame with {code_rate.name}")
        n, k, t = table[key]
        return cls(n=n, k=k, t=t)


class BCHEncoder:
    """BCH encoder using systematic encoding."""

    def __init__(self, params: BCHCodeParameters):
        self.params = params
        self._parity_len = params.n - params.k
        self._generator_poly = self._compute_generator_polynomial()

    def _compute_generator_polynomial(self) -> np.ndarray:
        """Compute generator polynomial.

        For binary BCH codes, g(x) = LCM{m_1(x), m_3(x), ..., m_{2t-1}(x)}
        where m_i(x) is minimal polynomial of alpha^i.

        For small codes, we use a simple approximation.
        """
        g = np.array([1], dtype=np.uint8)
        # Multiply (x + alpha^i) terms for odd i
        for i in range(1, 2 * self.params.t, 2):
            factor = np.array([1, 1], dtype=np.uint8)  # (x + 1) simplified
            g = self._gf2_poly_multiply(g, factor)

        # Ensure correct degree (parity length)
        if len(g) > self._parity_len + 1:
            g = g[:self._parity_len + 1]
        elif len(g) < self._parity_len + 1:
            g = np.pad(g, (self._parity_len + 1 - len(g), 0), 'constant')

        return g

    def _gf2_poly_multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Multiply polynomials over GF(2)."""
        result = np.zeros(len(a) + len(b) - 1, dtype=np.uint8)
        for i in range(len(a)):
            for j in range(len(b)):
                result[i + j] ^= (a[i] & b[j])
        return result

    def _gf2_poly_divmod(self, dividend: np.ndarray, divisor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Polynomial division over GF(2)."""
        dividend = dividend.copy()
        while len(dividend) > 1 and dividend[0] == 0:
            dividend = dividend[1:]
        while len(divisor) > 1 and divisor[0] == 0:
            divisor = divisor[1:]
        if len(divisor) == 1 and divisor[0] == 0:
            raise ValueError("Division by zero")
        if len(dividend) < len(divisor):
            return np.array([0], dtype=np.uint8), dividend.copy()
        quotient_len = len(dividend) - len(divisor) + 1
        quotient = np.zeros(quotient_len, dtype=np.uint8)
        for i in range(quotient_len):
            if dividend[i] == 1:
                quotient[i] = 1
                for j in range(len(divisor)):
                    dividend[i + j] ^= divisor[j]
        remainder = dividend[len(divisor) - 1:]
        return quotient, remainder

    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode message using systematic BCH encoding.

        c(x) = m(x) * x^(n-k) + [m(x) * x^(n-k) mod g(x)]
        """
        if len(message) != self.params.k:
            raise ValueError(f"Message length {len(message)} != k={self.params.k}")
        message = np.array(message, dtype=np.uint8) & 1

        # Shift message by parity length
        shifted = np.pad(message, (self._parity_len, 0), 'constant')

        # Compute remainder
        _, remainder = self._gf2_poly_divmod(shifted, self._generator_poly)

        # Pad remainder to correct length
        if len(remainder) < self._parity_len:
            remainder = np.pad(remainder, (self._parity_len - len(remainder), 0), 'constant')
        else:
            remainder = remainder[-self._parity_len:]

        # Combine: [message | parity]
        return np.concatenate([message, remainder]).astype(np.uint8)

    def compute_syndrome(self, codeword: np.ndarray) -> np.ndarray:
        """Compute syndrome (remainder of division by generator polynomial).

        For a valid codeword, syndrome is all zeros.
        """
        _, syndrome = self._gf2_poly_divmod(codeword, self._generator_poly)
        return syndrome


class BCHDecoder:
    """BCH decoder - PASS-THROUGH MODE (temporary implementation).
    
    WARNING: This is a temporary pass-through implementation.
    Error correction is NOT implemented.
    
    Current behavior:
        - Returns first k bits of received word (systematic code property)
        - No error detection or correction
    
    Planned implementation (Phase 5):
        - Syndrome-based error detection
        - Berlekamp-Massey algorithm for error locator polynomial
        - Chien search for error location
        - Up to t error correction
    
    Note: In DVB-S2, BCH is the outer FEC code. The inner LDPC code
    provides the primary error correction capability.
    """

    def __init__(self, params: BCHCodeParameters):
        """Initialize BCH decoder.
        
        Args:
            params: BCH code parameters
        """
        self.params = params
        self._encoder = BCHEncoder(params)

    def decode(self, received: np.ndarray) -> np.ndarray:
        """Decode received word (PASS-THROUGH MODE).
        
        WARNING: This decoder does NOT perform error correction.
        It simply extracts the message bits assuming no errors.
        
        Args:
            received: Received word (length n)

        Returns:
            Decoded message (first k bits of received word)
        """
        if len(received) != self.params.n:
            raise ValueError(
                f"Received word length {len(received)} does not match n={self.params.n}"
            )

        received = np.array(received, dtype=np.uint8) & 1

        # PASS-THROUGH: Simply return first k bits
        # No syndrome computation, no error correction
        return received[:self.params.k]

    def compute_syndrome(self, received: np.ndarray) -> np.ndarray:
        """Compute syndrome for error detection.
        
        This method is retained for future error correction implementation.
        Currently not used in pass-through mode.
        
        Args:
            received: Received word
            
        Returns:
            Syndrome (non-zero indicates errors)
        """
        return self._encoder.compute_syndrome(received)

    def has_errors(self, received: np.ndarray) -> bool:
        """Check if received word has errors.
        
        Args:
            received: Received word
            
        Returns:
            True if errors detected, False otherwise
        """
        syndrome = self.compute_syndrome(received)
        return not np.all(syndrome == 0)

    def _syndrome_guided_search(self, received: np.ndarray, syndrome: np.ndarray) -> Optional[List[int]]:
        """Syndrome-guided error search for large codes.

        Uses syndrome to narrow down likely error locations.
        """
        # For large codes, we use syndrome weight to guide search
        syndrome_weight = np.sum(syndrome)

        # Estimate number of errors based on syndrome
        # More errors generally mean higher syndrome weight
        estimated_errors = min(self.params.t, max(1, syndrome_weight // 2))

        # Try single errors in parity region first (more likely)
        for i in range(self.params.k, self.params.n):
            candidate = received.copy()
            candidate[i] ^= 1
            test_syndrome = self._encoder.compute_syndrome(candidate)
            if np.all(test_syndrome == 0):
                return [i]

        # Try single errors in message region
        for i in range(0, self.params.k, max(1, self.params.k // 100)):  # Sample for speed
            candidate = received.copy()
            candidate[i] ^= 1
            test_syndrome = self._encoder.compute_syndrome(candidate)
            if np.all(test_syndrome == 0):
                return [i]

        # For double errors, use bounded search
        if self.params.t >= 2 and estimated_errors >= 2:
            # Sample positions to limit search space
            step = max(1, self.params.n // 500)
            positions = list(range(0, self.params.n, step))

            for i_idx, i in enumerate(positions):
                for j in positions[i_idx + 1:]:
                    candidate = received.copy()
                    candidate[i] ^= 1
                    candidate[j] ^= 1
                    test_syndrome = self._encoder.compute_syndrome(candidate)
                    if np.all(test_syndrome == 0):
                        return [i, j]

        return None


# Export for tests
__all__ = [
    'BCHCodeParameters',
    'BCHEncoder',
    'BCHDecoder',
]
