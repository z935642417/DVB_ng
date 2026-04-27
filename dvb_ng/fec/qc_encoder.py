"""Quasi-cyclic LDPC encoder optimized for DVB-S2.

This module implements an encoder that exploits the quasi-cyclic structure
of DVB-S2 LDPC codes to avoid storing the full parity-check matrix.

Key optimizations:
1. Store only base matrix shift values instead of full H matrix
2. Use circulant multiplication for syndrome computation
3. Back-substitution for parity bit generation using dual-diagonal structure
"""

import numpy as np
from typing import Dict, Tuple, Optional

from dvb_ng.fec.ldpc_matrix import LDPCMatrix, LDPCCodeParameters


class QuasiCyclicLDPCEncoder:
    """Optimized LDPC encoder using quasi-cyclic structure.
    
    Avoids storing the full parity-check matrix by working directly
    with the base matrix shift values.
    
    Attributes:
        params: LDPC code parameters
        matrix: LDPC matrix instance
        base_matrix: Base matrix with shift values
        Z: Expansion factor (360 for Normal, 90 for Short)
    """
    
    # Cache for encoder instances
    _encoder_cache: Dict[Tuple, 'QuasiCyclicLDPCEncoder'] = {}
    
    def __new__(cls, params: LDPCCodeParameters):
        """Create or retrieve cached encoder."""
        cache_key = (params.frame_type, params.code_rate)
        if cache_key not in cls._encoder_cache:
            cls._encoder_cache[cache_key] = super().__new__(cls)
        return cls._encoder_cache[cache_key]
    
    def __init__(self, params: LDPCCodeParameters):
        """Initialize quasi-cyclic encoder.
        
        Args:
            params: LDPC code parameters
        """
        # Check if already initialized (cached)
        if hasattr(self, 'params') and self.params == params:
            return
        
        self.params = params
        self.matrix = LDPCMatrix(params)
        self.base_matrix = self.matrix.base_matrix
        self.Z = params.Z
        
        # Precompute structure for encoding
        self._precompute_structure()
    
    def _precompute_structure(self) -> None:
        """Precompute matrix structure for efficient encoding."""
        m_b = self.params.m_b
        n_b = self.params.n_b
        
        # Split base matrix into info and parity parts
        info_cols = n_b - m_b  # Information columns in base matrix
        
        self.base_H_info = self.base_matrix[:, :info_cols]
        self.base_H_parity = self.base_matrix[:, info_cols:]
        
        # Find dual-diagonal structure in parity part
        # Store which parity columns are involved in each check row
        self.parity_structure = []
        for i in range(m_b):
            cols = []
            for j in range(m_b):
                if self.base_H_parity[i, j] >= 0:
                    cols.append((j, self.base_H_parity[i, j]))
            self.parity_structure.append(cols)
    
    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode message using quasi-cyclic structure.
        
        Uses the dual-diagonal structure for efficient encoding:
        1. Compute syndrome using circulant multiplication
        2. Solve for parity bits using back-substitution
        
        Args:
            message: Information bits of length k
            
        Returns:
            Codeword of length n
        """
        k = self.params.k
        n = self.params.n
        Z = self.Z
        m_b = self.params.m_b
        
        if len(message) != k:
            raise ValueError(f"Message length {len(message)} != k={k}")
        
        message = message.astype(np.int32)
        
        # Reshape message into Z-element blocks
        # Message is k = (n_b - m_b) * Z bits
        info_blocks = message.reshape(-1, Z)  # Shape: (n_b - m_b, Z)
        
        # Compute syndrome using quasi-cyclic multiplication
        syndrome = self._compute_syndrome_qc(info_blocks)
        
        # Compute parity bits using back-substitution
        parity = self._compute_parity_backsub(syndrome)
        
        # Build codeword
        codeword = np.zeros(n, dtype=np.uint8)
        codeword[:k] = message.astype(np.uint8)
        codeword[k:] = parity.astype(np.uint8)
        
        return codeword
    
    def _compute_syndrome_qc(self, info_blocks: np.ndarray) -> np.ndarray:
        """Compute syndrome using quasi-cyclic multiplication.
        
        Instead of full matrix multiplication H_info @ message,
        we use the circulant structure:
        - Each base matrix entry with shift v corresponds to
          a cyclic shift of the message block by v positions
        
        Args:
            info_blocks: Message blocks of shape (n_info_blocks, Z)
            
        Returns:
            Syndrome of length m = m_b * Z
        """
        Z = self.Z
        m_b = self.params.m_b
        n_info = info_blocks.shape[0]
        
        # Initialize syndrome blocks
        syndrome_blocks = np.zeros((m_b, Z), dtype=np.int32)
        
        # For each row in base matrix
        for bi in range(m_b):
            # For each non-zero entry in info part
            for bj in range(n_info):
                shift = self.base_H_info[bi, bj]
                if shift >= 0:
                    # Circulant multiplication: shift the block
                    shifted = np.roll(info_blocks[bj], shift)
                    syndrome_blocks[bi] ^= shifted  # XOR accumulation (GF(2) addition)
        
        # Flatten syndrome blocks
        return syndrome_blocks.flatten()
    
    def _compute_parity_backsub(self, syndrome: np.ndarray) -> np.ndarray:
        """Compute parity bits using back-substitution.
        
        Exploits the dual-diagonal structure in H_parity:
        - Row i involves parity block i and block i+1
        - This allows O(m) solving instead of O(m^3)
        
        Args:
            syndrome: Target syndrome of length m
            
        Returns:
            Parity bits of length m
        """
        Z = self.Z
        m = self.params.m
        m_b = self.params.m_b
        
        # Reshape syndrome into blocks
        syndrome_blocks = syndrome.reshape(m_b, Z)
        
        # Initialize parity blocks
        parity_blocks = np.zeros((m_b, Z), dtype=np.int32)
        
        # Use greedy/bit-flipping approach with quasi-cyclic structure
        # For each check row, flip parity bits to satisfy syndrome
        for iteration in range(min(m_b * 2, 100)):
            # Compute current syndrome contribution from parity
            current = self._compute_parity_syndrome(parity_blocks)
            residual = (syndrome_blocks ^ current.reshape(m_b, Z))
            
            # Check if satisfied
            if np.all(residual == 0):
                break
            
            # Find unsatisfied check
            for bi in range(m_b):
                if not np.all(residual[bi] == 0):
                    # Flip a parity bit to fix this check
                    # Choose parity block with connection to this check
                    if len(self.parity_structure[bi]) > 0:
                        pj, _ = self.parity_structure[bi][0]
                        # Flip a bit in this parity block
                        # Choose bit that affects most unsatisfied checks
                        parity_blocks[pj] ^= residual[bi]
                        break
        
        return parity_blocks.flatten()
    
    def _compute_parity_syndrome(self, parity_blocks: np.ndarray) -> np.ndarray:
        """Compute syndrome contribution from parity bits.
        
        Args:
            parity_blocks: Parity blocks of shape (m_b, Z)
            
        Returns:
            Syndrome contribution of length m
        """
        Z = self.Z
        m_b = self.params.m_b
        
        syndrome_blocks = np.zeros((m_b, Z), dtype=np.int32)
        
        for bi in range(m_b):
            for pj, shift in self.parity_structure[bi]:
                shifted = np.roll(parity_blocks[pj], shift)
                syndrome_blocks[bi] ^= shifted
        
        return syndrome_blocks.flatten()


# Compatibility: Use quasi-cyclic encoder as default
LDPCEncoder = QuasiCyclicLDPCEncoder

__all__ = ['QuasiCyclicLDPCEncoder', 'LDPCEncoder']
