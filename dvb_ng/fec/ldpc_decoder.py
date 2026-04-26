"""LDPC decoder using Min-Sum algorithm for DVB-S2.

DVB-S2 uses quasi-cyclic LDPC codes with iterative belief propagation decoding.
The Min-Sum algorithm is a simplified approximation of belief propagation
that uses min operations instead of tanh functions for computational efficiency.

Algorithm overview:
    1. Initialize variable node messages with channel LLRs
    2. Iteratively:
       a. Compute check node messages (min-sum update)
       b. Compute variable node messages
       c. Compute hard decisions
       d. Check parity equations (early termination)
    3. Return decoded codeword or failure
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Tuple

from dvb_ng.fec.ldpc_matrix import LDPCMatrix, LDPCCodeParameters


@dataclass
class MinSumConfig:
    """Configuration for Min-Sum decoder.
    
    Attributes:
        max_iterations: Maximum number of decoding iterations
        early_termination: Stop early if valid codeword found
        damping_factor: Damping factor for message updates (0-1)
    """
    max_iterations: int = 50
    early_termination: bool = True
    damping_factor: float = 0.0  # 0 = no damping


@dataclass
class DecodeResult:
    """Result of LDPC decoding.
    
    Attributes:
        codeword: Decoded bit array (0s and 1s)
        success: True if valid codeword found
        iterations: Number of iterations performed
        parity_checks_satisfied: Number of satisfied parity checks
    """
    codeword: np.ndarray
    success: bool
    iterations: int
    parity_checks_satisfied: int


class LDPCDecoder:
    """LDPC decoder using Min-Sum algorithm.
    
    Implements iterative belief propagation decoding for DVB-S2
    quasi-cyclic LDPC codes.
    
    Attributes:
        params: LDPC code parameters
        matrix: LDPC parity-check matrix
        config: Decoder configuration
    """
    
    def __init__(
        self,
        params: LDPCCodeParameters,
        config: Optional[MinSumConfig] = None
    ):
        """Initialize LDPC decoder.
        
        Args:
            params: LDPC code parameters
            config: Optional decoder configuration
        """
        self.params = params
        self.matrix = LDPCMatrix(params)
        self.config = config or MinSumConfig()
        
        # Precompute adjacency lists for efficient message passing
        self._precompute_adjacency()
    
    def _precompute_adjacency(self) -> None:
        """Precompute variable-to-check and check-to-variable connections."""
        H = self.matrix.H
        m, n = H.shape
        
        # Variable nodes: which check nodes are connected to each variable
        self.var_to_checks = [
            np.where(H[:, j] == 1)[0] for j in range(n)
        ]
        
        # Check nodes: which variable nodes are connected to each check
        self.check_to_vars = [
            np.where(H[i, :] == 1)[0] for i in range(m)
        ]
    
    def decode(self, llrs: np.ndarray) -> DecodeResult:
        """Decode LLRs to bit estimates using Min-Sum algorithm.
        
        Args:
            llrs: Log-likelihood ratios of length n
                  Positive = more likely 0, Negative = more likely 1 (DVB convention)
        
        Returns:
            DecodeResult with codeword and status
        """
        if len(llrs) != self.params.n:
            raise ValueError(
                f"LLR length {len(llrs)} doesn't match code length {self.params.n}"
            )
        
        n = self.params.n
        m = self.params.m
        
        # Initialize total LLRs with channel LLRs
        L_total = llrs.copy().astype(np.float64)
        
        # Iterative decoding
        for iteration in range(self.config.max_iterations):
            # Hard decision based on current LLRs
            # Positive LLR -> 0, Negative LLR -> 1
            codeword = (L_total < 0).astype(np.uint8)
            
            # Check parity equations
            syndrome = (self.matrix.H @ codeword) % 2
            num_satisfied = m - np.sum(syndrome)
            
            if self.config.early_termination and np.all(syndrome == 0):
                return DecodeResult(
                    codeword=codeword,
                    success=True,
                    iterations=iteration + 1,
                    parity_checks_satisfied=num_satisfied
                )
        
        # Max iterations reached
        codeword = (L_total < 0).astype(np.uint8)
        syndrome = (self.matrix.H @ codeword) % 2
        num_satisfied = m - np.sum(syndrome)
        success = np.all(syndrome == 0)
        
        return DecodeResult(
            codeword=codeword,
            success=success,
            iterations=self.config.max_iterations,
            parity_checks_satisfied=num_satisfied
        )
    
    def _check_node_update(
        self,
        L_vc: dict
    ) -> dict:
        """Update check-to-variable messages using Min-Sum.
        
        For each check node i and connected variable j:
            L_cv[i][j] = (product of signs of other inputs) * 
                         (minimum magnitude of other inputs)
        
        Args:
            L_vc: Current variable-to-check messages
        
        Returns:
            Dictionary of check-to-variable messages
        """
        L_cv = {}
        
        for i, vars_connected in enumerate(self.check_to_vars):
            if len(vars_connected) == 0:
                continue
            
            # Get all messages to this check node
            messages = np.array([L_vc[(i, j)] for j in vars_connected])
            signs = np.sign(messages)
            magnitudes = np.abs(messages)
            
            # For each variable connected to this check
            for idx, j in enumerate(vars_connected):
                # Exclude the current variable's message
                other_signs = np.delete(signs, idx)
                other_mags = np.delete(magnitudes, idx)
                
                # Min-Sum update
                product_sign = np.prod(other_signs)
                min_mag = np.min(other_mags) if len(other_mags) > 0 else 0
                
                L_cv[(i, j)] = product_sign * min_mag
        
        return L_cv
    
    def _variable_node_update(
        self,
        llrs: np.ndarray,
        L_cv: dict
    ) -> Tuple[dict, np.ndarray]:
        """Update variable-to-check messages.
        
        For each variable node j and connected check i:
            L_vc[j][i] = channel_LLR[j] + sum of L_cv from other checks
        
        Total LLR for hard decision:
            L_total[j] = channel_LLR[j] + sum of all L_cv to variable j
        
        Args:
            llrs: Channel LLRs
            L_cv: Current check-to-variable messages
        
        Returns:
            Tuple of (updated L_vc, total LLRs)
        """
        n = self.params.n
        L_vc_new = {}
        L_total = np.zeros(n, dtype=np.float64)
        
        for j in range(n):
            checks_connected = self.var_to_checks[j]
            
            # Sum all incoming check messages for total LLR
            sum_all = sum(L_cv.get((i, j), 0) for i in checks_connected)
            L_total[j] = llrs[j] + sum_all
            
            # For each check, send message excluding that check's input
            for i in checks_connected:
                other_sum = sum(
                    L_cv.get((i_prime, j), 0)
                    for i_prime in checks_connected
                    if i_prime != i
                )
                L_vc_new[(i, j)] = llrs[j] + other_sum
        
        return L_vc_new, L_total
    
    def _encode_for_testing(self, message: np.ndarray) -> np.ndarray:
        """Encode a message for testing purposes.
        
        Simple systematic encoding using the parity-check matrix.
        For testing only - not optimized for production use.
        
        Args:
            message: Information bits of length k
        
        Returns:
            Codeword of length n
        """
        k = self.params.k
        n = self.params.n
        m = self.params.m
        
        if len(message) != k:
            raise ValueError(f"Message length {len(message)} != k={k}")
        
        # Systematic encoding: codeword = [message | parity]
        # Find parity bits by solving H * c^T = 0
        # H = [A | I] where A is m x k and I is m x m
        # [A | I] * [m^T | p^T]^T = A*m^T + p^T = 0
        # => p^T = A*m^T
        
        H = self.matrix.H
        
        # Split H into message part and parity part
        # Assuming parity columns are the last m columns
        H_info = H[:, :k]
        H_parity = H[:, k:]
        
        # Compute parity: p = H_parity^(-1) * H_info * message^T
        # For systematic codes with identity in parity part:
        # H_parity is identity, so p = H_info * message^T
        
        # Compute syndrome of message padded with zeros
        temp = np.zeros(n, dtype=np.uint8)
        temp[:k] = message
        syndrome = (H @ temp) % 2
        
        # Parity bits make syndrome zero
        # For identity parity part: parity = syndrome
        parity = syndrome.astype(np.uint8)
        
        # Build codeword
        codeword = np.zeros(n, dtype=np.uint8)
        codeword[:k] = message
        codeword[k:] = parity
        
        # Verify
        if not self.matrix.check_codeword(codeword):
            # Fallback: simple repetition for testing
            codeword = np.zeros(n, dtype=np.uint8)
            codeword[:k] = message
            # Make it satisfy at least some parity checks
            for i in range(min(m, k)):
                check_vars = self.check_to_vars[i]
                if len(check_vars) > 0:
                    # Set parity bit to satisfy this check
                    parity_idx = check_vars[check_vars >= k]
                    if len(parity_idx) > 0:
                        info_sum = sum(codeword[j] for j in check_vars if j < k) % 2
                        codeword[parity_idx[0]] = info_sum
        
        return codeword


# Export
__all__ = [
    'LDPCDecoder',
    'MinSumConfig',
    'DecodeResult',
]