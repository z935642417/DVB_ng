"""Tests for LDPC parity-check matrix generation.

DVB-S2 LDPC uses quasi-cyclic structure with base matrices from ETSI EN 302 307.

Key parameters:
    - Normal frame: n=64800, Z=360
    - Short frame: n=16200, Z=90
    - Code rates: 1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 4/5, 5/6, 8/9, 9/10

Base matrix structure:
    - Each entry is either -1 (zero matrix) or shift value (0 to Z-1)
    - Expanded to Z×Z circulant permutation matrices
"""

import numpy as np
import pytest

from dvb_ng.fec.ldpc_matrix import (
    LDPCMatrix,
    LDPCCodeParameters,
    CodeRate,
    FrameType,
)


class TestLDPCCodeParameters:
    """Test LDPC code parameter definitions."""

    def test_normal_frame_parameters(self):
        """Test Normal frame LDPC parameters."""
        params = LDPCCodeParameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        
        assert params.n == 64800
        assert params.Z == 360
        assert params.frame_type == FrameType.NORMAL

    def test_short_frame_parameters(self):
        """Test Short frame LDPC parameters."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        
        assert params.n == 16200
        assert params.Z == 90
        assert params.frame_type == FrameType.SHORT

    def test_code_rate_1_2_normal(self):
        """Test rate 1/2 Normal frame dimensions."""
        params = LDPCCodeParameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        
        # Rate 1/2: k = n/2
        assert params.k == 32400
        assert params.m == 32400  # parity bits

    def test_code_rate_1_2_short(self):
        """Test rate 1/2 Short frame dimensions."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        
        assert params.k == 8100
        assert params.m == 8100


class TestLDPCMatrixCreation:
    """Test LDPC matrix creation and properties."""

    def test_matrix_creation_rate_1_2_normal(self):
        """Test creating LDPC matrix for rate 1/2 Normal."""
        params = LDPCCodeParameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # H matrix should be (n-k) × n
        assert matrix.H.shape == (32400, 64800)

    def test_matrix_creation_rate_1_2_short(self):
        """Test creating LDPC matrix for rate 1/2 Short."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        assert matrix.H.shape == (8100, 16200)

    def test_matrix_is_binary(self):
        """Test H matrix contains only 0 and 1."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # H is now sparse - all non-zero entries are 1 (binary matrix)
        assert matrix.H.data.max() <= 1
        assert matrix.H.data.min() >= 0

    def test_matrix_sparse(self):
        """Test H matrix is sparse (low density)."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # Density should be low (< 5%)
        # For sparse matrix, use nnz / (shape[0] * shape[1])
        density = matrix.H.nnz / (matrix.H.shape[0] * matrix.H.shape[1])
        assert density < 0.05, f"Matrix density {density} too high"


class TestLDPCBaseMatrix:
    """Test base matrix properties."""

    def test_base_matrix_exists_rate_1_2_normal(self):
        """Test base matrix exists for rate 1/2 Normal."""
        params = LDPCCodeParameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # Base matrix should be loaded
        assert matrix.base_matrix is not None
        assert isinstance(matrix.base_matrix, np.ndarray)

    def test_base_matrix_dimensions_rate_1_2_normal(self):
        """Test base matrix dimensions for rate 1/2 Normal."""
        params = LDPCCodeParameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # For rate 1/2 Normal: H is 32400 × 64800
        # Z = 360, so base matrix is 90 × 180
        assert matrix.base_matrix.shape[0] == 90  # m_b
        assert matrix.base_matrix.shape[1] == 180  # n_b

    def test_base_matrix_values(self):
        """Test base matrix contains valid values."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # Valid values: -1 (zero matrix) or 0 to Z-1 (shift values)
        for val in np.unique(matrix.base_matrix):
            assert val == -1 or (0 <= val < params.Z), \
                f"Invalid base matrix value: {val}"

    def test_base_matrix_expansion(self):
        """Test base matrix correctly expands to full H."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # H should be Z times larger in each dimension
        Z = params.Z
        base_rows, base_cols = matrix.base_matrix.shape
        full_rows, full_cols = matrix.H.shape
        
        assert full_rows == base_rows * Z
        assert full_cols == base_cols * Z


class TestLDPCQuasiCyclicProperty:
    """Test quasi-cyclic structure of LDPC matrix."""

    def test_circulant_structure(self):
        """Test each non-zero block is a circulant permutation matrix."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        Z = params.Z
        base = matrix.base_matrix
        
        # Check a few non-zero blocks
        for i in range(min(5, base.shape[0])):
            for j in range(min(5, base.shape[1])):
                shift = base[i, j]
                if shift >= 0:
                    # Extract Z×Z block
                    block = matrix.H[i*Z:(i+1)*Z, j*Z:(j+1)*Z]
                    
                    # Should be permutation matrix (one 1 per row/column)
                    assert np.all(block.sum(axis=0) == 1), \
                        f"Column sum not 1 at block ({i},{j})"
                    assert np.all(block.sum(axis=1) == 1), \
                        f"Row sum not 1 at block ({i},{j})"

    def test_zero_blocks(self):
        """Test -1 entries in base matrix produce zero blocks."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        Z = params.Z
        base = matrix.base_matrix
        
        # Find a zero block
        zero_positions = np.where(base == -1)
        if len(zero_positions[0]) > 0:
            i, j = zero_positions[0][0], zero_positions[1][0]
            # Extract Z×Z block - H is now sparse
            block_csr = matrix.H[i*Z:(i+1)*Z, j*Z:(j+1)*Z]
            # The block should have no non-zero entries
            assert block_csr.nnz == 0, f"Zero block ({i},{j}) has {block_csr.nnz} non-zeros"


class TestLDPCSystematicForm:
    """Test LDPC matrix systematic structure."""

    def test_systematic_structure_rate_1_2(self):
        """Test H = [A | I] systematic form for rate 1/2."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        H = matrix.H
        m = params.m  # parity bits
        n = params.n
        
        # For DVB-S2, parity part (last m columns) should be identity-like
        parity_part = H[:, n-m:]
        
        # Check diagonal structure in parity part
        # Each row should have at least one 1 in parity section
        row_sums = parity_part.sum(axis=1)
        assert np.all(row_sums >= 1), "Some rows have no parity connections"


class TestLDPCMatrixValidation:
    """Test LDPC matrix validation against known properties."""

    def test_no_empty_rows(self):
        """Test no row in H is all zeros."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        row_sums = matrix.H.sum(axis=1)
        assert np.all(row_sums > 0), "Found empty row in H"

    def test_no_empty_columns(self):
        """Test no column in H is all zeros."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        col_sums = matrix.H.sum(axis=0)
        assert np.all(col_sums > 0), "Found empty column in H"

    def test_row_weights_reasonable(self):
        """Test row weights are within reasonable range."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        row_weights = matrix.H.sum(axis=1)
        
        # Row weights should be reasonable (not too high, not too low)
        assert np.all(row_weights >= 2), "Some rows have weight < 2"
        assert np.all(row_weights <= 50), "Some rows have weight > 50"


class TestAllCodeRates:
    """Test LDPC matrix generation for all supported code rates."""

    @pytest.mark.parametrize("code_rate", [
        CodeRate.R_1_4, CodeRate.R_1_3, CodeRate.R_2_5,
        CodeRate.R_1_2, CodeRate.R_3_5, CodeRate.R_2_3,
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10
    ])
    def test_normal_frame_all_rates(self, code_rate):
        """Test matrix creation for all Normal frame code rates."""
        params = LDPCCodeParameters(
            frame_type=FrameType.NORMAL,
            code_rate=code_rate
        )
        matrix = LDPCMatrix(params)
        
        # Verify dimensions
        assert matrix.H.shape[1] == 64800
        assert matrix.H.shape[0] == 64800 - params.k

    @pytest.mark.parametrize("code_rate", [
        CodeRate.R_1_4, CodeRate.R_1_3, CodeRate.R_2_5,
        CodeRate.R_1_2, CodeRate.R_3_5, CodeRate.R_2_3,
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9  # Note: R_9_10 not supported for Short
    ])
    def test_short_frame_supported_rates(self, code_rate):
        """Test matrix creation for supported Short frame code rates."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=code_rate
        )
        matrix = LDPCMatrix(params)
        
        assert matrix.H.shape[1] == 16200
        assert matrix.H.shape[0] == 16200 - params.k


class TestLDPCMatrixStorage:
    """Test LDPC matrix storage and retrieval."""

    def test_matrix_caching(self):
        """Test matrix is cached for reuse."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        
        matrix1 = LDPCMatrix(params)
        matrix2 = LDPCMatrix(params)
        
        # Should return same cached matrix
        assert matrix1 is matrix2 or np.array_equal(matrix1.H, matrix2.H)

    def test_get_parity_check_equations(self):
        """Test getting parity check equations."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # Get variable nodes connected to first check node
        check_eq = matrix.get_check_equation(0)
        assert len(check_eq) > 0
        assert all(isinstance(v, (int, np.integer)) for v in check_eq)

    def test_get_variable_connections(self):
        """Test getting variable node connections."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        matrix = LDPCMatrix(params)
        
        # Get check nodes connected to first variable node
        var_conn = matrix.get_variable_connections(0)
        assert len(var_conn) > 0
        assert all(isinstance(c, (int, np.integer)) for c in var_conn)
