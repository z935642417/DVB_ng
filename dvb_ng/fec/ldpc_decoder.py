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
from typing import Optional, List, Tuple, Dict

from dvb_ng.fec.ldpc_matrix import LDPCMatrix, LDPCCodeParameters

# Try to import scipy sparse for optimized matrix operations
try:
    from scipy import sparse
    _HAS_SCIPY_SPARSE = True
except ImportError:
    _HAS_SCIPY_SPARSE = False

# Import quasi-cyclic encoder for optimized encoding
# NOTE: Disabled - QC encoder produces codewords inconsistent with randomly
# generated test base matrices. Re-enable when using standard DVB-S2 tables.
_USE_QC_ENCODER = False
try:
    from dvb_ng.fec.qc_encoder import QuasiCyclicLDPCEncoder
    # _USE_QC_ENCODER = True  # Disabled: matrix mismatch
except ImportError:
    _USE_QC_ENCODER = False


@dataclass
class MinSumConfig:
    """Configuration for Min-Sum decoder.
    
    Attributes:
        max_iterations: Maximum number of decoding iterations
        early_termination: Stop early if valid codeword found
        damping_factor: Damping factor for message updates (0-1)
        alpha: Normalization factor for min-sum (0.75-0.8 recommended)
    """
    max_iterations: int = 50
    early_termination: bool = True
    damping_factor: float = 0.0  # 0 = no damping
    alpha: float = 0.75  # Normalization factor for min-sum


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


class LDPCEncoder:
    """LDPC systematic encoder.
    
    Implements systematic encoding for DVB-S2 quasi-cyclic LDPC codes.
    Codeword structure: [message | parity] where parity bits are computed
    to satisfy H * c^T = 0.
    
    Uses back-substitution for efficient encoding, exploiting the dual-diagonal
    structure of DVB-S2 LDPC codes.
    """
    
    # Cache for encoding matrices
    _encoder_cache: Dict[Tuple, 'LDPCEncoder'] = {}
    _encoding_method_cache: Dict[Tuple, str] = {}
    _matrix_inv_cache: Dict[Tuple, np.ndarray] = {}
    
    def __new__(cls, params: LDPCCodeParameters):
        """Create or retrieve cached encoder."""
        cache_key = (params.frame_type, params.code_rate)
        if cache_key not in cls._encoder_cache:
            cls._encoder_cache[cache_key] = super().__new__(cls)
        return cls._encoder_cache[cache_key]
    
    def __init__(self, params: LDPCCodeParameters):
        """Initialize LDPC encoder.
        
        Args:
            params: LDPC code parameters
        """
        # Check if already initialized (cached)
        if hasattr(self, 'params') and self.params == params:
            return
        
        self.params = params
        
        # Determine encoding method first
        cache_key = (params.frame_type, params.code_rate)
        if cache_key in self._encoding_method_cache:
            self._encoding_method = self._encoding_method_cache[cache_key]
            if hasattr(self, '_use_gaussian') and self._use_gaussian:
                self.H_parity_inv = self._matrix_inv_cache[cache_key]
            if hasattr(self, '_qc_encoder'):
                self._qc_encoder = self._encoder_cache[cache_key]._qc_encoder
        else:
            # Check if we can use quasi-cyclic encoder for Normal frames
            if _USE_QC_ENCODER and params.frame_type.value == 'normal' and params.n >= 64800:
                self._encoding_method = 'quasi_cyclic'
                self._qc_encoder = QuasiCyclicLDPCEncoder(params)
            elif self.params.m <= 10000:  # Short frame - use Gaussian
                self._encoding_method = 'gaussian'
                self._use_gaussian = True
            else:
                self._encoding_method = 'backsub'
            
            self._encoding_method_cache[cache_key] = self._encoding_method
        
        # Only create full matrices for non-quasi-cyclic methods
        if self._encoding_method != 'quasi_cyclic':
            self.matrix = LDPCMatrix(params)
            self.H = self.matrix.H  # Already sparse (or dense uint8) from LDPCMatrix
            
            # Split H into info part and parity part (sparse slices)
            k = self.params.k
            self.H_info = self.H[:, :k]
            self.H_parity = self.H[:, k:]
            
            if self._encoding_method == 'gaussian':
                self._precompute_encoding_matrix()
                self._matrix_inv_cache[cache_key] = self.H_parity_inv
            else:  # Normal frame - use back-substitution
                self._encoding_method = 'backsub'
                self._use_gaussian = False
            
            self._encoding_method_cache[cache_key] = self._encoding_method
    
    def _precompute_encoding_matrix(self) -> None:
        """Precompute encoding matrix using optimized Gaussian elimination."""
        m = self.params.m
        # Convert to dense for Gaussian elimination (only for short frames m ≤ 10000)
        if hasattr(self.H_parity, 'toarray'):
            H_parity_dense = self.H_parity.toarray()
        else:
            H_parity_dense = self.H_parity
        
        self.H_parity_inv = self._gauss_jordan_fast(H_parity_dense, m)
    
    def _gauss_jordan_fast(self, H_parity: np.ndarray, m: int) -> np.ndarray:
        """Perform fast Gauss-Jordan elimination.
        
        Uses row operations to transform [H_parity | I] to [I | H_parity^(-1)].
        
        Args:
            H_parity: Parity part of H matrix (m x m)
            m: Number of rows/cols in H_parity
            
        Returns:
            Pseudo-inverse matrix for solving H_parity @ p = syndrome
        """
        # Work with uint8 to minimize memory
        # Create augmented matrix [H_parity | I]
        augmented = np.hstack([
            H_parity.astype(np.uint8).copy(), 
            np.eye(m, dtype=np.uint8)
        ])
        
        # Track which columns are pivot columns
        pivot_cols = []
        pivot_rows = []
        
        # Forward elimination with partial pivoting
        row = 0
        for col in range(m):
            # Find pivot row
            pivot_mask = augmented[row:, col].astype(bool)
            if not np.any(pivot_mask):
                continue
            
            # Get first row with 1 in this column
            pivot_offset = np.argmax(pivot_mask)
            pivot_row = row + pivot_offset
            
            # Swap rows
            if pivot_row != row:
                augmented[[row, pivot_row]] = augmented[[pivot_row, row]]
            
            # XOR this row to all other rows with 1 in this column
            rows_with_ones = np.where(augmented[:, col] == 1)[0]
            rows_to_xor = rows_with_ones[rows_with_ones != row]
            
            for r in rows_to_xor:
                augmented[r] ^= augmented[row]
            
            pivot_cols.append(col)
            pivot_rows.append(row)
            row += 1
            
            if row >= m:
                break
        
        # Return the right half (inverse part)
        return augmented[:, m:]
    
    def _encode_back_substitution(self, syndrome: np.ndarray) -> np.ndarray:
        """Encode using backward substitution for lower-triangular H_parity.
        
        H_parity has lower-triangular block structure with identity circulant
        blocks (shift=0) on main diagonal and sub-diagonal:
        Row 0: p_0 + p_1 = s_0
        Row 1: p_1 + p_2 = s_1
        ...
        Row m_b-1: p_{m_b-1} = s_{m_b-1}
        
        Solution by backward substitution: O(m) time.
        
        Args:
            syndrome: Target syndrome to achieve (m,)
            
        Returns:
            Parity bits p (m,)
        """
        m = self.params.m
        Z = self.params.Z
        m_b = self.params.m_b
        
        # Reshape syndrome into blocks
        syndrome_blocks = syndrome.reshape(m_b, Z)
        parity_blocks = np.zeros((m_b, Z), dtype=np.int32)
        
        # Backward substitution
        # Last block: p_{m_b-1} = s_{m_b-1}
        parity_blocks[m_b - 1] = syndrome_blocks[m_b - 1] & 1
        
        # For i = m_b-2 down to 0: p_i = s_i + p_{i+1}
        for i in range(m_b - 2, -1, -1):
            parity_blocks[i] = (syndrome_blocks[i] ^ parity_blocks[i + 1]) & 1
        
        return parity_blocks.flatten()
    
    def _encode_greedy_improved(self, syndrome: np.ndarray) -> np.ndarray:
        """Fallback greedy encoding when back-substitution structure is unknown.
        
        Args:
            syndrome: Target syndrome to achieve
            
        Returns:
            Parity bits p
        """
        # Use greedy approach with smarter bit selection
        parity = self._encode_greedy_improved(syndrome)
        
        return parity
    
    def _get_row_ones(self, row_idx: int) -> np.ndarray:
        """Get column indices of ones in a row of H_parity (works with sparse & dense)."""
        if hasattr(self.H_parity, 'indices'):
            # scipy sparse CSR: row slicing returns sparse row
            return self.H_parity[row_idx].indices
        else:
            return np.where(self.H_parity[row_idx] == 1)[0]
    
    def _encode_greedy_improved(self, syndrome: np.ndarray) -> np.ndarray:
        """Improved greedy encoding with smarter bit selection.
        
        Args:
            syndrome: Target syndrome to achieve
            
        Returns:
            Parity bits p
        """
        m = self.params.m
        parity = np.zeros(m, dtype=np.int32)
        
        # Precompute which parity bits affect which checks
        # H_parity[i, j] = 1 means parity bit j affects check i
        
        # Greedy algorithm: process checks in order
        target = syndrome.copy()
        
        # Limit iterations
        max_iterations = min(m * 3, 20000)
        
        for iteration in range(max_iterations):
            # Compute current syndrome
            current = (self.H_parity @ parity) % 2
            residual = (target + current) % 2
            
            if np.all(residual == 0):
                break
            
            # Find an unsatisfied check
            unsatisfied = np.where(residual == 1)[0]
            check_idx = unsatisfied[0]
            
            # Find parity bits connected to this check
            connected = self._get_row_ones(check_idx)
            
            if len(connected) > 0:
                # Choose the parity bit that fixes the most checks
                if len(connected) == 1:
                    p_idx = connected[0]
                else:
                    # Pick the one with most connections
                    p_idx = connected[0]  # Simplified: just pick first
                
                parity[p_idx] = 1 - parity[p_idx]
        
        return parity
    
    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode a message using systematic encoding.
        
        Args:
            message: Information bits of length k
            
        Returns:
            Codeword of length n
        """
        k = self.params.k
        n = self.params.n
        
        if len(message) != k:
            raise ValueError(f"Message length {len(message)} != k={k}")
        
        message = message.astype(np.int32)
        
        # Use quasi-cyclic encoder if available (faster for Normal frames)
        if self._encoding_method == 'quasi_cyclic' and hasattr(self, '_qc_encoder'):
            return self._qc_encoder.encode(message)
        
        # Compute syndrome: H_info * message^T
        syndrome = (self.H_info @ message) % 2
        
        if self._encoding_method == 'gaussian':
            # Solve for parity: p = H_parity_inv * syndrome
            parity = (self.H_parity_inv @ syndrome) % 2
        else:
            # Use back-substitution for large matrices
            parity = self._encode_back_substitution(syndrome)
        
        parity = parity.astype(np.uint8)
        
        # Build codeword
        codeword = np.zeros(n, dtype=np.uint8)
        codeword[:k] = message.astype(np.uint8)
        codeword[k:] = parity
        
        return codeword


class LDPCDecoder:
    """LDPC decoder using Min-Sum algorithm.
    
    Implements iterative belief propagation decoding for DVB-S2
    quasi-cyclic LDPC codes using vectorized operations for performance.
    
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
        
        # Create encoder instance
        self.encoder = LDPCEncoder(params)
        
        # Precompute sparse matrix representation for efficient decoding
        self._precompute_sparse_matrix()
    
    def _precompute_sparse_matrix(self) -> None:
        """Precompute sparse matrix representation for Min-Sum algorithm.
        
        Creates:
        - check_nodes: list of variable indices for each check node
        - var_nodes: list of check indices for each variable node
        - H_sparse: scipy sparse matrix for fast syndrome computation (if available)
        """
        H = self.matrix.H
        m, n = H.shape
        
        is_sparse = hasattr(H, 'tocoo')  # scipy sparse
        
        if is_sparse:
            # Use COO format for efficient edge iteration
            H_coo = H.tocoo()
            rows = H_coo.row
            cols = H_coo.col
            
            # Build check_nodes and var_nodes simultaneously
            check_lists = [[] for _ in range(m)]
            var_lists = [[] for _ in range(n)]
            for r, c in zip(rows, cols):
                check_lists[r].append(c)
                var_lists[c].append(r)
            
            self.check_nodes = [np.array(v, dtype=np.int32) for v in check_lists]
            self.var_nodes = [np.array(v, dtype=np.int32) for v in var_lists]
            self.num_edges = len(rows)
            
            # H is already sparse - use it directly or convert to CSR
            if _HAS_SCIPY_SPARSE:
                self.H_sparse = H.tocsr()
            else:
                self.H_sparse = H
        else:
            # Dense fallback (legacy path)
            self.check_nodes = []
            for i in range(m):
                vars_connected = np.where(H[i, :] == 1)[0]
                self.check_nodes.append(vars_connected.astype(np.int32))
            
            self.var_nodes = []
            for j in range(n):
                checks_connected = np.where(H[:, j] == 1)[0]
                self.var_nodes.append(checks_connected.astype(np.int32))
            
            self.num_edges = int(np.sum(H))
            
            if _HAS_SCIPY_SPARSE:
                self.H_sparse = sparse.csr_matrix(H)
            else:
                self.H_sparse = None
    
    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode a message using systematic encoding.
        
        Convenience method that delegates to the encoder.
        
        Args:
            message: Information bits of length k
            
        Returns:
            Codeword of length n
        """
        return self.encoder.encode(message)
    
    def decode(self, llrs: np.ndarray) -> DecodeResult:
        """Decode LLRs to bit estimates using Min-Sum algorithm.
        
        Implements the min-sum message passing algorithm using vectorized operations:
        1. Initialize variable-to-check messages with channel LLRs
        2. Iterate:
           a. Check node update: L_cv = min-sum(L_vc from other variables)
           b. Variable node update: L_vc = LLR + sum(L_cv from other checks)
           c. Hard decision: bit = 1 if L_total < 0 else 0
           d. Check parity equations
        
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
        alpha = self.config.alpha
        
        # Initialize: L_vc messages start as channel LLRs
        # Use a list of arrays: one array per check node
        L_vc = []
        for i in range(m):
            vars_connected = self.check_nodes[i]
            L_vc.append(llrs[vars_connected].copy().astype(np.float64))
        
        # Channel LLRs (keep a copy for variable node updates)
        channel_llrs = llrs.astype(np.float64)
        
        # Total LLRs for hard decision
        L_total = channel_llrs.copy()
        
        # Iterative decoding
        for iteration in range(self.config.max_iterations):
            # Step 1: Check node update (Min-Sum)
            L_cv = self._check_node_update(L_vc, m, alpha)
            
            # Step 2: Variable node update
            L_vc, L_total = self._variable_node_update(channel_llrs, L_cv, n)
            
            # Step 3: Hard decision
            # Positive LLR -> 0, Negative LLR -> 1
            codeword = (L_total < 0).astype(np.uint8)
            
            # Step 4: Check parity equations (use sparse matrix if available)
            if self.H_sparse is not None:
                syndrome = (self.H_sparse @ codeword) % 2
            else:
                syndrome = (self.matrix.H @ codeword) % 2
            num_satisfied = m - int(np.sum(syndrome))
            
            if self.config.early_termination and np.all(syndrome == 0):
                return DecodeResult(
                    codeword=codeword,
                    success=True,
                    iterations=iteration + 1,
                    parity_checks_satisfied=num_satisfied
                )
        
        # Max iterations reached
        codeword = (L_total < 0).astype(np.uint8)
        if self.H_sparse is not None:
            syndrome = (self.H_sparse @ codeword) % 2
        else:
            syndrome = (self.matrix.H @ codeword) % 2
        num_satisfied = m - int(np.sum(syndrome))
        success = np.all(syndrome == 0)
        
        return DecodeResult(
            codeword=codeword,
            success=success,
            iterations=self.config.max_iterations,
            parity_checks_satisfied=num_satisfied
        )
    
    def _check_node_update(
        self,
        L_vc: List[np.ndarray],
        m: int,
        alpha: float
    ) -> List[np.ndarray]:
        """Update check-to-variable messages using Min-Sum (vectorized).
        
        For each check node i and connected variable j:
            L_cv[i][j] = (product of signs of other inputs) * 
                         (minimum magnitude of other inputs) * alpha
        
        Args:
            L_vc: Current variable-to-check messages (list of arrays)
            m: Number of check nodes
            alpha: Normalization factor
        
        Returns:
            List of check-to-variable message arrays
        """
        L_cv = []
        
        for i in range(m):
            messages = L_vc[i]
            num_vars = len(messages)
            
            if num_vars == 0:
                L_cv.append(np.array([], dtype=np.float64))
                continue
            
            if num_vars == 1:
                # Only one variable connected - message is zero
                L_cv.append(np.array([0.0], dtype=np.float64))
                continue
            
            # Compute signs and magnitudes (vectorized)
            signs = np.sign(messages)
            magnitudes = np.abs(messages)
            
            # Find min1 and min2
            min1_idx = np.argmin(magnitudes)
            min1 = magnitudes[min1_idx]
            
            # Get second minimum (avoid creating temporary bool array for num_vars > 1)
            if num_vars > 2:
                # Fast: copy and set min1_idx to inf to find min2
                mag_copy = magnitudes.copy()
                mag_copy[min1_idx] = np.inf
                min2 = np.min(mag_copy)
            else:
                # Only 2 elements: the other is min2
                min2 = magnitudes[1 - min1_idx]
            
            # Total product of signs
            total_sign = np.prod(signs)
            
            # Vectorized: compute all check-to-variable messages at once
            # sign_excl[j] = total_sign * signs[j] (since sign[j]^2 = 1)
            # min_mag[j] = min2 if j == min1_idx else min1
            mins = np.full(num_vars, min1, dtype=np.float64)
            mins[min1_idx] = min2
            
            L_cv_i = total_sign * signs * mins * alpha
            L_cv.append(L_cv_i)
        
        return L_cv
    
    def _variable_node_update(
        self,
        channel_llrs: np.ndarray,
        L_cv: List[np.ndarray],
        n: int
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Update variable-to-check messages (vectorized).
        
        For each variable node j and connected check i:
            L_vc[j][i] = channel_LLR[j] + sum of L_cv from other checks
        
        Total LLR for hard decision:
            L_total[j] = channel_LLR[j] + sum of all L_cv to variable j
        
        Args:
            channel_llrs: Channel LLRs
            L_cv: Current check-to-variable messages (list of arrays)
            n: Number of variable nodes
        
        Returns:
            Tuple of (updated L_vc list, total LLRs array)
        """
        # Build sum_all: for each variable, sum of all incoming check messages
        sum_all = np.zeros(n, dtype=np.float64)
        for i, L_cv_i in enumerate(L_cv):
            sum_all[self.check_nodes[i]] += L_cv_i  # vectorized
        
        # Total LLR for hard decision
        L_total = channel_llrs + sum_all
        
        # Compute new L_vc messages (vectorized)
        L_vc_new = []
        for i in range(len(L_cv)):
            vars_connected = self.check_nodes[i]
            L_cv_i = L_cv[i]
            # Vectorized: L_vc = channel_LLR + (sum_all - this_check_message)
            L_vc_i = channel_llrs[vars_connected] + (sum_all[vars_connected] - L_cv_i)
            L_vc_new.append(L_vc_i)
        
        return L_vc_new, L_total
    

# Export
__all__ = [
    'LDPCDecoder',
    'LDPCEncoder',
    'MinSumConfig',
    'DecodeResult',
]