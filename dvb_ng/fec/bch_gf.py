"""BCH encoder/decoder using GaloisField (Sub-task B).

BCH codec for m=4, n=15, t=2 using GF(16) arithmetic.

Parameters:
    m=4: GF(2^4) = GF(16)
    n=15: Codeword length
    t=2: Error correction capability
    k=7: Message length

Generator polynomial:
    g(x) = lcm(φ_1(x), φ_3(x)) = x^8 + x^7 + x^6 + x^4 + 1
    where φ_1 and φ_3 are minimal polynomials of α and α^3
"""

import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass

from dvb_ng.fec.gf import GaloisField


@dataclass
class BCHParams:
    """BCH code parameters."""
    m: int  # Field extension degree
    n: int  # Codeword length
    k: int  # Message length
    t: int  # Error correction capability
    
    def __post_init__(self):
        self.gf = GaloisField(self.m)


class BCHEncoder:
    """BCH encoder using systematic encoding."""
    
    def __init__(self, params: BCHParams):
        self.params = params
        self.gf = params.gf
        self.generator_poly = self._compute_generator_polynomial()
    
    def _compute_generator_polynomial(self) -> np.ndarray:
        """Compute generator polynomial g(x) = lcm(φ_1, φ_3, ..., φ_{2t-1}).
        
        For t=2: g(x) = lcm(φ_1, φ_3)
        
        Known result for m=4, t=2:
            g(x) = x^8 + x^7 + x^6 + x^4 + 1
        """
        # For m=4, t=2, we know the generator polynomial
        # g(x) = x^8 + x^7 + x^6 + x^4 + 1
        # Coefficients: [1, 1, 1, 0, 1, 0, 0, 0, 1]
        if self.params.m == 4 and self.params.t == 2:
            return np.array([1, 1, 1, 0, 1, 0, 0, 0, 1], dtype=np.uint8)
        
        # For other parameters, compute from minimal polynomials
        # Start with φ_1(x) = minimal polynomial of α
        g = self._minimal_polynomial(1)
        
        # Multiply by minimal polynomials of α^3, α^5, ..., α^{2t-1}
        for i in range(3, 2 * self.params.t + 1, 2):
            phi_i = self._minimal_polynomial(i)
            g = self._gf2_poly_gcd_lcm(g, phi_i, mode='lcm')
        
        return g
    
    def _minimal_polynomial(self, power: int) -> np.ndarray:
        """Compute minimal polynomial of α^power."""
        # For GF(16), we can use known minimal polynomials
        # φ_1(x) = x^4 + x + 1  (conjugates: α, α^2, α^4, α^8)
        # φ_3(x) = x^4 + x^3 + x^2 + x + 1  (conjugates: α^3, α^6, α^12, α^9)
        
        if self.params.m == 4:
            if power in [1, 2, 4, 8]:
                # φ_1(x) = x^4 + x + 1
                return np.array([1, 0, 0, 1, 1], dtype=np.uint8)
            elif power in [3, 6, 9, 12]:
                # φ_3(x) = x^4 + x^3 + x^2 + x + 1
                return np.array([1, 1, 1, 1, 1], dtype=np.uint8)
            else:
                # Other powers
                return np.array([1, 0, 0, 1, 1], dtype=np.uint8)
        
        # Default: return φ_1
        return np.array([1, 0, 0, 1, 1], dtype=np.uint8)
    
    def _gf2_poly_multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Multiply two polynomials over GF(2)."""
        result = np.zeros(len(a) + len(b) - 1, dtype=np.uint8)
        for i in range(len(a)):
            for j in range(len(b)):
                result[i + j] ^= (a[i] & b[j])
        return result
    
    def _gf2_poly_divmod(self, dividend: np.ndarray, divisor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Polynomial division over GF(2)."""
        dividend = dividend.copy()
        
        # Remove leading zeros
        while len(dividend) > 1 and dividend[0] == 0:
            dividend = dividend[1:]
        
        divisor_clean = divisor.copy()
        while len(divisor_clean) > 1 and divisor_clean[0] == 0:
            divisor_clean = divisor_clean[1:]
        
        if len(divisor_clean) == 1 and divisor_clean[0] == 0:
            raise ValueError("Division by zero")
        
        if len(dividend) < len(divisor_clean):
            return np.array([0], dtype=np.uint8), dividend.copy()
        
        quotient_len = len(dividend) - len(divisor_clean) + 1
        quotient = np.zeros(quotient_len, dtype=np.uint8)
        
        for i in range(quotient_len):
            if dividend[i] == 1:
                quotient[i] = 1
                for j in range(len(divisor_clean)):
                    dividend[i + j] ^= divisor_clean[j]
        
        remainder = dividend[quotient_len:]
        return quotient, remainder
    
    def _gf2_poly_gcd_lcm(self, a: np.ndarray, b: np.ndarray, mode: str = 'gcd') -> np.ndarray:
        """Compute GCD or LCM of two polynomials."""
        if mode == 'lcm':
            # lcm(a, b) = (a * b) / gcd(a, b)
            prod = self._gf2_poly_multiply(a, b)
            g = self._gf2_poly_gcd_lcm(a, b, mode='gcd')
            q, _ = self._gf2_poly_divmod(prod, g)
            return q
        
        # GCD using Euclidean algorithm
        while len(b) > 1 or b[0] != 0:
            _, r = self._gf2_poly_divmod(a, b)
            a, b = b, r
            # Remove leading zeros from b
            while len(b) > 1 and b[0] == 0:
                b = b[1:]
        
        return a
    
    def _evaluate_poly(self, poly: np.ndarray, x: int) -> int:
        """Evaluate polynomial at x using Horner's method."""
        result = 0
        for coeff in poly:
            result = self.gf.add(self.gf.multiply(result, x), coeff)
        return result
    
    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode message using systematic BCH encoding.

        c(x) = m(x) * x^(n-k) + [m(x) * x^(n-k) mod g(x)]

        Output format: array[i] = coefficient of x^{n-1-i} (high degree first).
        Systematic: first k bits are message, last (n-k) bits are parity.
        """
        if len(message) != self.params.k:
            raise ValueError(f"Message length {len(message)} != k={self.params.k}")

        message = np.array(message, dtype=np.uint8) & 1

        # Shift message by (n-k) positions
        parity_len = self.params.n - self.params.k
        shifted = np.pad(message, (0, parity_len), 'constant')

        # Compute remainder: r(x) = shifted(x) mod g(x)
        _, remainder = self._gf2_poly_divmod(shifted, self.generator_poly)

        # Pad remainder to correct length
        if len(remainder) < parity_len:
            remainder = np.pad(remainder, (parity_len - len(remainder), 0), 'constant')
        elif len(remainder) > parity_len:
            remainder = remainder[-parity_len:]

        # Form systematic codeword: [message | remainder]
        return np.concatenate([message, remainder]).astype(np.uint8)
    
    def _compute_syndromes(self, received: np.ndarray) -> np.ndarray:
        """Compute syndromes S_j = r(α^j) for j = 1, 2, ..., 2t.

        Array is high-degree-first: array[i] = coefficient of x^{n-1-i}.
        Syndrome S_j = r(α^j) = sum received[i] * (α^j)^{n-1-i}
        """
        t = self.params.t
        n = self.params.n
        syndromes = np.zeros(2 * t, dtype=np.int32)

        alpha = 2  # Primitive element

        for j in range(1, 2 * t + 1):
            result = 0
            alpha_j = self.gf.power(alpha, j)

            for i in range(len(received)):
                if received[i]:
                    # array[i] = coeff of x^{n-1-i}, so exponent = n-1-i
                    power = n - 1 - i
                    term = self.gf.power(alpha_j, power)
                    result = self.gf.add(result, term)

            syndromes[j - 1] = result

        return syndromes


class BCHDecoder:
    """BCH decoder using Berlekamp-Massey and Chien search."""
    
    def __init__(self, params: BCHParams):
        self.params = params
        self.gf = params.gf
        self.encoder = BCHEncoder(params)
    
    def decode(self, received: np.ndarray) -> np.ndarray:
        """Decode received word.

        For high-degree-first format:
        - array[0:k] = message bits
        - array[k:n] = parity bits
        """
        if len(received) != self.params.n:
            raise ValueError(f"Received length {len(received)} != n={self.params.n}")

        received = np.array(received, dtype=np.uint8) & 1

        # Compute syndromes
        syndromes = self.encoder._compute_syndromes(received)

        # Check if valid codeword (all syndromes zero)
        if np.all(syndromes == 0):
            return received[:self.params.k]

        # Find error locator polynomial
        sigma = self._berlekamp_massey(syndromes)

        # Find error locations using Chien search
        error_locations = self._chien_search(sigma)

        # Check if correctable
        if len(error_locations) > self.params.t:
            raise RuntimeError(f"Too many errors: {len(error_locations)} > {self.params.t}")

        if len(error_locations) != len(sigma) - 1:
            raise RuntimeError(f"Cannot correct: found {len(error_locations)} roots but degree is {len(sigma)-1}")

        # Correct errors
        corrected = received.copy()
        for loc in error_locations:
            if 0 <= loc < len(corrected):
                corrected[loc] ^= 1

        # Verify correction
        final_syndromes = self.encoder._compute_syndromes(corrected)
        if not np.all(final_syndromes == 0):
            raise RuntimeError("Decoding failed - errors not fully corrected")

        return corrected[:self.params.k]
    
    def _berlekamp_massey(self, syndromes: np.ndarray) -> np.ndarray:
        """Berlekamp-Massey algorithm to find error locator polynomial.

        Returns sigma(x) = 1 + sigma_1*x + sigma_2*x^2 + ... + sigma_L*x^L
        """
        n = len(syndromes)
        t = self.params.t

        # Initialize
        sigma = np.zeros(t + 1, dtype=np.int32)
        sigma[0] = 1  # sigma_0 = 1

        b = np.zeros(t + 1, dtype=np.int32)
        b[0] = 1

        L = 0  # Current number of errors
        m = 1  # Number of iterations since L updated

        for i in range(n):
            # Compute discrepancy delta
            delta = syndromes[i]
            for j in range(1, min(L + 1, t + 1)):
                # Check bounds before accessing syndromes
                idx = i - j
                if idx >= 0 and idx < n and j < len(sigma) and sigma[j] != 0 and syndromes[idx] != 0:
                    term = self.gf.multiply(sigma[j], syndromes[idx])
                    delta = self.gf.add(delta, term)

            if delta == 0:
                # No discrepancy
                m += 1
            elif 2 * L <= i:
                # Update sigma and L
                sigma_new = sigma.copy()

                # sigma_new(x) = sigma(x) - delta * b(x) * x^m
                for j in range(t + 1 - m):
                    if b[j] != 0:
                        term = self.gf.multiply(delta, b[j])
                        sigma_new[j + m] = self.gf.add(sigma_new[j + m], term)

                # b(x) = sigma(x) / delta
                if delta != 1:
                    delta_inv = self.gf.inverse(delta)
                    b = sigma.copy()
                    for j in range(t + 1):
                        if b[j] != 0:
                            b[j] = self.gf.multiply(b[j], delta_inv)
                else:
                    b = sigma.copy()

                sigma = sigma_new
                L = i + 1 - L
                m = 1
            else:
                # Update sigma without changing L
                for j in range(t + 1 - m):
                    if b[j] != 0:
                        term = self.gf.multiply(delta, b[j])
                        sigma[j + m] = self.gf.add(sigma[j + m], term)
                m += 1

        # Truncate to actual length
        sigma = sigma[:L + 1]
        return sigma
    
    def _chien_search(self, sigma: np.ndarray) -> List[int]:
        """Chien search to find roots of error locator polynomial.

        Returns list of error positions as array indices.

        Syndrome convention: array[i] = coeff of x^{n-1-i}, so
        error at array index i contributes α^{j*(n-1-i)} to S_j.
        Error locator polynomial has root at α^{-(n-1-i)} = α^{(i+1) % n}.
        Chien search evaluates sigma at α^{(n-k) % n} for k = 0..n-1.
        When sigma(α^{(n-k) % n}) = 0, the array index is n-1-k.
        """
        error_positions = []
        n = self.params.n

        for k in range(n):
            # Evaluate sigma at alpha^{(n-k) % n}
            result = 0
            alpha_power = self.gf.power(2, (n - k) % n)

            x_power = 1  # x^0 = 1
            for coeff in sigma:
                if coeff != 0:
                    term = self.gf.multiply(coeff, x_power)
                    result = self.gf.add(result, term)
                x_power = self.gf.multiply(x_power, alpha_power)

            if result == 0:
                # Root found at alpha^{(n-k) % n} → array index = n-1-k
                error_positions.append(n - 1 - k)

        return error_positions


__all__ = ['BCHParams', 'BCHEncoder', 'BCHDecoder']
