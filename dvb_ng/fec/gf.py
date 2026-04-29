"""Galois Field GF(2^m) arithmetic for BCH codes.

Provides finite field operations using log/anti-log tables for O(1) performance.
Supports m=4 (GF(16)), m=14 (GF(2^14)), and m=16 (GF(2^16)) for DVB-S2.

Primitive polynomials from ETSI EN 302 307:
- m=4:  x^4 + x + 1           (0b10011)
- m=14: x^14 + x^5 + x^3 + x + 1  (0b100000000101001)
- m=16: x^16 + x^5 + x^3 + x^2 + 1 (0b10000000011010011)
"""

import numpy as np
from typing import Dict


class GaloisField:
    """Galois Field GF(2^m) arithmetic.
    
    Uses log/anti-log tables for fast multiplication and division.
    Addition and subtraction are XOR in GF(2^m).
    
    Attributes:
        m: Field extension degree
        q: Field size (2^m)
        primitive_poly: Primitive polynomial coefficients
        log_table: Logarithm table (element -> power of alpha)
        alog_table: Anti-logarithm table (power of alpha -> element)
    """
    
    # Primitive polynomials for supported field sizes
    PRIMITIVE_POLYS: Dict[int, int] = {
        4: 0b10011,              # x^4 + x + 1
        14: 0b100000000101001,   # x^14 + x^5 + x^3 + x + 1
        16: 0b10000000011010011, # x^16 + x^5 + x^3 + x^2 + 1
    }
    
    def __init__(self, m: int):
        """Initialize GF(2^m).
        
        Args:
            m: Field extension degree (must be in PRIMITIVE_POLYS)
            
        Raises:
            KeyError: If m is not supported
        """
        if m not in self.PRIMITIVE_POLYS:
            raise KeyError(f"No primitive polynomial for m={m}. Supported: {list(self.PRIMITIVE_POLYS.keys())}")
        
        self.m = m
        self.q = 2 ** m
        self.primitive_poly = self.PRIMITIVE_POLYS[m]
        
        # Build log/anti-log tables
        self._build_tables()
    
    def _build_tables(self):
        """Build log and anti-log tables.

        alpha (represented as 2, binary '10') is a primitive element.
        We generate all powers of alpha modulo the primitive polynomial.
        """
        self.log_table = np.zeros(self.q, dtype=np.int32)
        self.alog_table = np.zeros(self.q, dtype=np.int32)

        # Mark log[0] as invalid (-1)
        self.log_table[0] = -1

        # Generate all powers of alpha
        # alpha^0 = 1
        alpha_i = 1

        for i in range(self.q - 1):
            self.alog_table[i] = alpha_i
            self.log_table[alpha_i] = i

            # Multiply by alpha (shift left by 1)
            # This is equivalent to multiplying by x in polynomial representation
            alpha_i = alpha_i << 1

            # If degree >= m, reduce modulo primitive polynomial
            if alpha_i >= self.q:
                # XOR with primitive polynomial (without leading 1)
                alpha_i ^= self.primitive_poly

        # Set alog[q-1] = alog[0] = 1 because alpha^(q-1) = alpha^0
        self.alog_table[self.q - 1] = self.alog_table[0]
    
    def add(self, a: int, b: int) -> int:
        """Add two field elements.
        
        Addition in GF(2^m) is bitwise XOR.
        
        Args:
            a: First element (0 <= a < q)
            b: Second element (0 <= b < q)
            
        Returns:
            Sum a + b
        """
        return a ^ b
    
    def subtract(self, a: int, b: int) -> int:
        """Subtract two field elements.
        
        Subtraction is the same as addition in GF(2^m).
        
        Args:
            a: First element
            b: Second element
            
        Returns:
            Difference a - b (same as a + b)
        """
        return a ^ b
    
    def multiply(self, a: int, b: int) -> int:
        """Multiply two field elements using log tables.
        
        a * b = alpha^(log[a] + log[b]) = alog[(log[a] + log[b]) mod (q-1)]
        
        Args:
            a: First element (0 <= a < q)
            b: Second element (0 <= b < q)
            
        Returns:
            Product a * b
        """
        if a == 0 or b == 0:
            return 0
        
        # (log[a] + log[b]) mod (q-1)
        log_sum = (self.log_table[a] + self.log_table[b]) % (self.q - 1)
        return int(self.alog_table[log_sum])
    
    def divide(self, a: int, b: int) -> int:
        """Divide two field elements.
        
        a / b = alpha^(log[a] - log[b]) = alog[(log[a] - log[b]) mod (q-1)]
        
        Args:
            a: Dividend
            b: Divisor (must be non-zero)
            
        Returns:
            Quotient a / b
            
        Raises:
            ZeroDivisionError: If b is 0
        """
        if b == 0:
            raise ZeroDivisionError("Division by zero in GF")
        if a == 0:
            return 0
        
        # (log[a] - log[b]) mod (q-1)
        log_diff = (self.log_table[a] - self.log_table[b]) % (self.q - 1)
        return int(self.alog_table[log_diff])
    
    def inverse(self, a: int) -> int:
        """Compute multiplicative inverse.
        
        a^(-1) = alpha^(-log[a]) = alog[(q-1 - log[a]) mod (q-1)]
        
        Args:
            a: Element to invert (must be non-zero)
            
        Returns:
            Multiplicative inverse of a
            
        Raises:
            ZeroDivisionError: If a is 0
        """
        if a == 0:
            raise ZeroDivisionError("Inverse of zero")
        
        # -log[a] mod (q-1)
        log_inv = (-self.log_table[a]) % (self.q - 1)
        return int(self.alog_table[log_inv])
    
    def power(self, a: int, n: int) -> int:
        """Compute a raised to power n.
        
        a^n = alpha^(n * log[a])
        
        Args:
            a: Base element
            n: Exponent (can be negative for inverse)
            
        Returns:
            a^n
        """
        if a == 0:
            return 0 if n > 0 else 1  # 0^0 = 1 by convention
        if n == 0:
            return 1
        
        # (n * log[a]) mod (q-1)
        log_pow = (n * self.log_table[a]) % (self.q - 1)
        return int(self.alog_table[log_pow])
    
    def __repr__(self) -> str:
        return f"GaloisField(m={self.m}, q={self.q})"


# Export
__all__ = ['GaloisField']
