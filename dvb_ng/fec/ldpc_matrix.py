"""LDPC parity-check matrix generation for DVB-S2.

DVB-S2 uses quasi-cyclic LDPC codes with the following structure:
    - Base matrix H_b: m_b × n_b matrix with entries in {-1, 0, 1, ..., Z-1}
    - -1 represents Z×Z zero matrix
    - Non-negative values v represent Z×Z circulant permutation matrix
      with 1s shifted by v positions
    - Full matrix H: (m_b × Z) × (n_b × Z) binary matrix

Parameters:
    Normal frame: n=64800, Z=360
    Short frame: n=16200, Z=90

Base matrices are defined in ETSI EN 302 307 standard tables.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
from enum import Enum

# Try to import scipy sparse for memory-efficient matrices
try:
    from scipy import sparse as _scipy_sparse
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


class FrameType(Enum):
    """DVB-S2 frame types."""
    SHORT = "short"
    NORMAL = "normal"


class CodeRate(Enum):
    """DVB-S2 code rates."""
    R_1_4 = (1, 4)
    R_1_3 = (1, 3)
    R_2_5 = (2, 5)
    R_1_2 = (1, 2)
    R_3_5 = (3, 5)
    R_2_3 = (2, 3)
    R_3_4 = (3, 4)
    R_4_5 = (4, 5)
    R_5_6 = (5, 6)
    R_8_9 = (8, 9)
    R_9_10 = (9, 10)
    
    def __init__(self, num: int, den: int):
        self.num = num
        self.den = den
        self.rate = num / den


@dataclass
class LDPCCodeParameters:
    """LDPC code parameters.
    
    Attributes:
        frame_type: Frame type (NORMAL or SHORT)
        code_rate: Code rate enum
        n: Codeword length
        k: Information bits
        m: Parity bits (n - k)
        Z: Expansion factor (360 for Normal, 90 for Short)
    """
    frame_type: FrameType
    code_rate: CodeRate
    
    def __post_init__(self):
        """Compute derived parameters."""
        # Set n and Z based on frame type
        if self.frame_type == FrameType.NORMAL:
            self.n = 64800
            self.Z = 360
        else:  # SHORT
            self.n = 16200
            self.Z = 90
        
        # Compute k from code rate
        self.k = int(self.n * self.code_rate.rate)
        self.m = self.n - self.k  # Parity bits
        
        # Compute base matrix dimensions
        self.n_b = self.n // self.Z
        self.m_b = self.m // self.Z


class LDPCMatrix:
    """LDPC parity-check matrix generator and manager.
    
    Implements quasi-cyclic LDPC codes from DVB-S2 standard.
    
    Attributes:
        params: LDPC code parameters
        base_matrix: Base matrix H_b with shift values
        H: Full parity-check matrix
    """
    
    # Cache for matrices
    _matrix_cache: Dict[Tuple[FrameType, CodeRate], 'LDPCMatrix'] = {}
    
    def __new__(cls, params: LDPCCodeParameters):
        """Create or retrieve cached matrix."""
        cache_key = (params.frame_type, params.code_rate)
        if cache_key not in cls._matrix_cache:
            cls._matrix_cache[cache_key] = super().__new__(cls)
        return cls._matrix_cache[cache_key]
    
    def __init__(self, params: LDPCCodeParameters):
        """Initialize LDPC matrix.
        
        Args:
            params: LDPC code parameters
        """
        # Check if already initialized (cached)
        if hasattr(self, 'params') and self.params == params:
            return
        
        self.params = params
        self.base_matrix = self._load_base_matrix()
        self.H = self._expand_to_full_matrix()
    
    def _load_base_matrix(self) -> np.ndarray:
        """Load base matrix for current parameters.
        
        For now, implements rate 1/2. Other rates to be added.
        
        Returns:
            Base matrix H_b with shape (m_b, n_b)
            Entries: -1 (zero) or shift values 0 to Z-1
        """
        # Rate 1/2 base matrix (simplified version)
        # In full implementation, load from standard tables
        if self.params.code_rate == CodeRate.R_1_2:
            return self._get_rate_1_2_base_matrix()
        else:
            # Default to rate 1/2 for now
            # TODO: Implement other rates
            return self._get_rate_1_2_base_matrix()
    
    def _get_rate_1_2_base_matrix(self) -> np.ndarray:
        """Get base matrix for rate 1/2.
        
        For Normal frame: n=64800, k=32400, m=32400
        Z=360, n_b=180, m_b=90
        
        For Short frame: n=16200, k=8100, m=8100
        Z=90, n_b=180, m_b=90
        """
        m_b = self.params.m_b
        n_b = self.params.n_b
        
        # Create a simple structured base matrix
        # This is a placeholder - real matrices come from DVB-S2 standard
        base = np.full((m_b, n_b), -1, dtype=np.int32)
        
        # Simple structure: diagonal in parity part
        # First half: information bits, second half: parity bits
        info_cols = n_b // 2
        parity_cols = n_b - info_cols
        
        # Information part: ensure each column has at least one connection
        np.random.seed(42)  # For reproducibility
        
        # First pass: ensure connectivity
        # Each information column connects to at least 2 check rows
        for j in range(info_cols):
            # Connect to 2-3 check rows
            num_connections = np.random.randint(2, 4)
            check_rows = np.random.choice(m_b, size=num_connections, replace=False)
            for i in check_rows:
                if base[i, j] == -1:
                    base[i, j] = np.random.randint(0, self.params.Z)
        
        # Second pass: add more connections for better code performance
        for i in range(m_b):
            # Connect to a few more information columns
            additional = np.random.choice(info_cols, size=2, replace=False)
            for j in additional:
                if base[i, j] == -1:
                    base[i, j] = np.random.randint(0, self.params.Z)
        
        # Parity part: lower-triangular structure for efficient encoding
        # Each row i connects to parity blocks at i (main diagonal) and
        # optionally i+1 (sub-diagonal). This ensures H_parity is invertible
        # and enables O(m) backward-substitution encoding.
        for i in range(m_b):
            # Main diagonal: identity block
            if i < parity_cols:
                base[i, info_cols + i] = 0
            # Sub-diagonal: identity block (for all rows except last)
            if i + 1 < parity_cols:
                base[i, info_cols + i + 1] = 0
        
        # Ensure parity columns also have connections
        for j in range(info_cols, n_b):
            col_has_connection = np.any(base[:, j] >= 0)
            if not col_has_connection:
                # Add at least one connection
                i = np.random.randint(0, m_b)
                base[i, j] = 0
        
        return base
    
    def _expand_to_full_matrix(self):
        """Expand base matrix to full parity-check matrix (sparse).
        
        Each entry in base matrix expands to Z×Z block:
        - -1 -> Z×Z zero matrix
        - v (>=0) -> Z×Z circulant permutation matrix with shift v
        
        Returns:
            scipy.sparse.csr_matrix (or dense np.ndarray if scipy unavailable)
        """
        Z = self.params.Z
        m_b, n_b = self.base_matrix.shape
        m = m_b * Z
        n = n_b * Z
        
        if _HAS_SCIPY:
            return self._expand_to_sparse(Z, m_b, n_b, m, n)
        else:
            return self._expand_to_dense(Z, m_b, n_b, m, n)
    
    def _expand_to_sparse(self, Z, m_b, n_b, m, n):
        """Build sparse CSR matrix from base matrix."""
        rows = []
        cols = []
        
        for bi in range(m_b):
            for bj in range(n_b):
                shift = self.base_matrix[bi, bj]
                if shift >= 0:
                    # Circulant permutation: ones at (i, (i+shift)%Z)
                    base_row = bi * Z
                    base_col = bj * Z
                    for i_local in range(Z):
                        rows.append(base_row + i_local)
                        cols.append(base_col + (i_local + shift) % Z)
        
        data = np.ones(len(rows), dtype=np.uint8)
        H_sparse = _scipy_sparse.coo_matrix(
            (data, (rows, cols)), shape=(m, n), dtype=np.uint8
        )
        return H_sparse.tocsr()
    
    def _expand_to_dense(self, Z, m_b, n_b, m, n):
        """Fallback: build dense numpy array."""
        H = np.zeros((m, n), dtype=np.uint8)
        for bi in range(m_b):
            for bj in range(n_b):
                shift = self.base_matrix[bi, bj]
                if shift >= 0:
                    block = self._create_circulant_block(Z, shift)
                    H[bi*Z:(bi+1)*Z, bj*Z:(bj+1)*Z] = block
        return H
    
    def _create_circulant_block(self, Z: int, shift: int) -> np.ndarray:
        """Create Z×Z circulant permutation matrix.
        
        Creates identity matrix with rows cyclically shifted by 'shift' positions.
        
        Args:
            Z: Block size
            shift: Shift value (0 to Z-1)
            
        Returns:
            Z×Z binary matrix
        """
        block = np.zeros((Z, Z), dtype=np.uint8)
        for i in range(Z):
            j = (i + shift) % Z
            block[i, j] = 1
        return block
    
    def get_check_equation(self, check_idx: int) -> List[int]:
        """Get variable nodes connected to a check node."""
        if _HAS_SCIPY and hasattr(self.H, 'indices'):
            return list(self.H[check_idx].indices)
        return [int(v) for v in np.where(self.H[check_idx, :] == 1)[0]]
    
    def get_variable_connections(self, var_idx: int) -> List[int]:
        """Get check nodes connected to a variable node."""
        if _HAS_SCIPY and hasattr(self.H, 'getcol'):
            return list(self.H.getcol(var_idx).indices)
        return [int(c) for c in np.where(self.H[:, var_idx] == 1)[0]]
    
    def check_codeword(self, codeword: np.ndarray) -> bool:
        """Check if codeword satisfies all parity checks.
        
        Args:
            codeword: Candidate codeword of length n
            
        Returns:
            True if valid codeword (H * c^T = 0), False otherwise
        """
        if len(codeword) != self.params.n:
            raise ValueError(f"Codeword length {len(codeword)} != n={self.params.n}")
        
        # Compute syndrome: H * c^T (mod 2)
        syndrome = (self.H @ codeword) % 2
        return np.all(syndrome == 0)
    
    def get_matrix_info(self) -> dict:
        """Get information about the parity-check matrix.
        
        Returns:
            Dictionary with matrix statistics
        """
        if _HAS_SCIPY and hasattr(self.H, 'sum'):
            row_weights = np.array(self.H.sum(axis=1)).flatten()
            col_weights = np.array(self.H.sum(axis=0)).flatten()
            nnz = self.H.nnz
            total_size = self.H.shape[0] * self.H.shape[1]
        else:
            row_weights = self.H.sum(axis=1)
            col_weights = self.H.sum(axis=0)
            nnz = np.sum(self.H)
            total_size = self.H.size
        
        return {
            'shape': self.H.shape,
            'n': self.params.n,
            'k': self.params.k,
            'm': self.params.m,
            'Z': self.params.Z,
            'density': nnz / total_size,
            'min_row_weight': int(np.min(row_weights)),
            'max_row_weight': int(np.max(row_weights)),
            'avg_row_weight': float(np.mean(row_weights)),
            'min_col_weight': int(np.min(col_weights)),
            'max_col_weight': int(np.max(col_weights)),
            'avg_col_weight': float(np.mean(col_weights)),
        }


# Export
__all__ = [
    'LDPCMatrix',
    'LDPCCodeParameters',
    'CodeRate',
    'FrameType',
]
