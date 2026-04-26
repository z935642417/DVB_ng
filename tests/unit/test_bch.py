"""Tests for BCH encoder and decoder.

NOTE: BCH decoder currently operates in PASS-THROUGH MODE.
Error correction is NOT implemented. See BCHDecoder docstring for details.

DVB-S2 uses BCH as the outer FEC code. The inner LDPC code provides
primary error correction. BCH corrects residual errors after LDPC.

BCH parameters from ETSI EN 302 307:
- NORMAL frame (n=64800): Various k and t depending on code rate
- SHORT frame (n=16200): Various k and t depending on code rate
"""

import numpy as np
import pytest

from dvb_ng.fec.bch import BCHEncoder, BCHDecoder, BCHCodeParameters
from dvb_ng.core.types import CodeRate, FrameType


class TestBCHCodeParameters:
    """Tests for BCH code parameter lookup."""

    def test_normal_frame_qpsk_1_2_params(self):
        """Test BCH parameters for NORMAL frame QPSK 1/2."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        assert params.n == 64800
        assert params.k == 32208
        assert params.t == 12

    def test_normal_frame_qpsk_2_3_params(self):
        """Test BCH parameters for NORMAL frame QPSK 2/3."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_2_3
        )
        assert params.n == 64800
        assert params.k == 43040
        assert params.t == 10

    def test_normal_frame_qpsk_8_9_params(self):
        """Test BCH parameters for NORMAL frame QPSK 8/9."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_8_9
        )
        assert params.n == 64800
        assert params.k == 57472
        assert params.t == 8

    def test_short_frame_qpsk_1_2_params(self):
        """Test BCH parameters for SHORT frame QPSK 1/2."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        assert params.n == 16200
        assert params.k == 7032
        assert params.t == 12

    def test_invalid_code_rate_raises_error(self):
        """Test invalid code rate raises error."""
        # R_9_10 with QPSK SHORT is not in the table
        with pytest.raises(ValueError):
            BCHCodeParameters.get_parameters(
                frame_type=FrameType.SHORT,
                code_rate=CodeRate.R_9_10
            )


class TestBCHEncoder:
    """Tests for BCH encoder."""

    def test_encoder_creation(self):
        """Test BCH encoder can be created with valid parameters."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)
        assert encoder.params == params

    def test_encode_zero_message(self):
        """Test encoding zero message produces valid codeword."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        # Zero message
        message = np.zeros(params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        # Codeword should have correct length
        assert len(codeword) == params.n
        # Systematic code: message should be in the codeword
        assert np.array_equal(codeword[:params.k], message)

    def test_encode_all_ones_message(self):
        """Test encoding all-ones message."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        # All ones message
        message = np.ones(params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        assert len(codeword) == params.n
        assert np.array_equal(codeword[:params.k], message)

    def test_encode_random_message(self):
        """Test encoding random binary message."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        # Random message
        np.random.seed(42)
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        assert len(codeword) == params.n
        assert np.array_equal(codeword[:params.k], message)

    def test_encoded_codeword_is_valid(self):
        """Test that encoded codeword passes parity check."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        np.random.seed(42)
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        # Verify codeword is divisible by generator polynomial
        syndrome = encoder.compute_syndrome(codeword)
        assert np.all(syndrome == 0)

    def test_encode_wrong_message_length_raises_error(self):
        """Test encoding message with wrong length raises error."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        # Wrong message length
        message = np.zeros(params.k + 10, dtype=np.uint8)
        with pytest.raises(ValueError):
            encoder.encode(message)


class TestBCHDecoderPassThroughMode:
    """Tests for BCH decoder in PASS-THROUGH MODE.
    
    WARNING: These tests verify the temporary pass-through implementation.
    The decoder does NOT perform error correction.
    See BCHDecoder docstring for details.
    """

    def test_decoder_creation(self):
        """Test BCH decoder can be created."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        decoder = BCHDecoder(params)
        assert decoder.params == params

    def test_decode_pass_through_no_errors(self):
        """Test pass-through decoding of error-free codeword.
        
        In pass-through mode, decoder should return first k bits.
        """
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)

        # Original message
        np.random.seed(42)
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)

        # Encode
        codeword = encoder.encode(message)

        # Decode (pass-through)
        decoded = decoder.decode(codeword)

        # Should return first k bits (message part)
        assert np.array_equal(decoded, message)

    def test_decode_pass_through_systematic_property(self):
        """Test pass-through decoder preserves systematic code property."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)

        for seed in range(5):
            np.random.seed(seed)
            message = np.random.randint(0, 2, params.k, dtype=np.uint8)

            codeword = encoder.encode(message)
            decoded = decoder.decode(codeword)

            assert np.array_equal(decoded, message)

    def test_decode_with_errors_pass_through(self):
        """Test pass-through behavior with errors (no correction).
        
        With errors in codeword, pass-through decoder returns corrupted message.
        This is expected behavior - error correction is NOT implemented.
        """
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)

        np.random.seed(42)
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        # Add error in message portion
        corrupted = codeword.copy()
        corrupted[5] ^= 1  # Flip bit at position 5

        # Pass-through decode
        decoded = decoder.decode(corrupted)

        # Should return corrupted message (no correction)
        # First k bits of corrupted codeword
        expected_corrupted_message = corrupted[:params.k]
        assert np.array_equal(decoded, expected_corrupted_message)

    def test_syndrome_computation_retained(self):
        """Test syndrome computation method is retained for future use."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)

        # Valid codeword
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        # Syndrome should be zero for valid codeword
        syndrome = decoder.compute_syndrome(codeword)
        assert np.all(syndrome == 0)

        # Corrupted codeword
        corrupted = codeword.copy()
        corrupted[0] ^= 1
        syndrome_corrupted = decoder.compute_syndrome(corrupted)
        
        # Syndrome should be non-zero for corrupted codeword
        assert not np.all(syndrome_corrupted == 0)

    def test_has_errors_method(self):
        """Test has_errors detection method."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)
        decoder = BCHDecoder(params)

        # Valid codeword
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        assert not decoder.has_errors(codeword)

        # Corrupted codeword
        corrupted = codeword.copy()
        corrupted[0] ^= 1
        assert decoder.has_errors(corrupted)


class TestBCHSystematicProperty:
    """Tests for systematic code property."""

    def test_short_frame_systematic_property(self):
        """Test that SHORT frame BCH code is systematic."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        np.random.seed(42)
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        # For systematic code, message should be first k bits
        assert np.array_equal(codeword[:params.k], message)

    def test_normal_frame_systematic_property(self):
        """Test that NORMAL frame BCH code is systematic."""
        params = BCHCodeParameters.get_parameters(
            frame_type=FrameType.NORMAL,
            code_rate=CodeRate.R_1_2
        )
        encoder = BCHEncoder(params)

        np.random.seed(42)
        message = np.random.randint(0, 2, params.k, dtype=np.uint8)
        codeword = encoder.encode(message)

        # For systematic code, message should be first k bits
        assert np.array_equal(codeword[:params.k], message)
