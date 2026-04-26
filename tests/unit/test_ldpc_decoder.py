"""Tests for LDPC decoder using Min-Sum algorithm."""

import numpy as np
import pytest

from dvb_ng.fec.ldpc_decoder import LDPCDecoder, MinSumConfig
from dvb_ng.fec.ldpc_matrix import (
    LDPCCodeParameters,
    CodeRate,
    FrameType,
)


class TestMinSumConfig:
    """Test Min-Sum decoder configuration."""

    def test_default_config(self):
        """Test default Min-Sum configuration."""
        config = MinSumConfig()
        assert config.max_iterations == 50
        assert config.early_termination is True

    def test_custom_config(self):
        """Test custom Min-Sum configuration."""
        config = MinSumConfig(max_iterations=10, early_termination=False)
        assert config.max_iterations == 10
        assert config.early_termination is False


class TestLDPCDecoderCreation:
    """Test LDPC decoder creation and initialization."""

    def test_decoder_creation_rate_1_2_short(self):
        """Test creating decoder for rate 1/2 short frame."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        decoder = LDPCDecoder(params)
        assert decoder.params == params
        assert decoder.matrix is not None
        assert decoder.params.n == 16200
        assert decoder.params.k == 8100


class TestLDPCDecodingBasic:
    """Test basic LDPC decoding functionality."""

    def test_decode_returns_correct_length(self):
        """Test decoder returns codeword of correct length."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        decoder = LDPCDecoder(params)
        
        n = params.n
        llrs = -10.0 * np.ones(n, dtype=np.float32)
        
        result = decoder.decode(llrs)
        
        assert len(result.codeword) == n
        assert result.iterations >= 1

    def test_decode_returns_valid_result_structure(self):
        """Test decoder returns properly structured result."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        decoder = LDPCDecoder(params)
        
        n = params.n
        llrs = np.random.randn(n).astype(np.float32)
        
        result = decoder.decode(llrs)
        
        assert isinstance(result.codeword, np.ndarray)
        assert result.codeword.dtype == np.uint8
        assert result.iterations <= decoder.config.max_iterations
        assert hasattr(result, 'parity_checks_satisfied')


class TestLDPCDecoderValidation:
    """Test input validation."""

    def test_decode_wrong_length_raises_error(self):
        """Test decoding with wrong LLR length raises error."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=CodeRate.R_1_2
        )
        decoder = LDPCDecoder(params)
        
        # Wrong length LLRs
        wrong_llrs = np.zeros(params.n - 1, dtype=np.float32)
        
        with pytest.raises(ValueError):
            decoder.decode(wrong_llrs)


class TestLDPCAllCodeRates:
    """Test LDPC decoder for all supported code rates."""

    @pytest.mark.parametrize("code_rate", [
        CodeRate.R_1_4, CodeRate.R_1_3, CodeRate.R_2_5,
        CodeRate.R_1_2, CodeRate.R_3_5, CodeRate.R_2_3,
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9,
    ])
    def test_short_frame_all_rates(self, code_rate):
        """Test decoder works for all short frame code rates."""
        params = LDPCCodeParameters(
            frame_type=FrameType.SHORT,
            code_rate=code_rate
        )
        config = MinSumConfig(max_iterations=3)
        decoder = LDPCDecoder(params, config=config)
        
        # Simple test: random LLRs
        n = params.n
        llrs = np.random.randn(n).astype(np.float32) * 2
        
        result = decoder.decode(llrs)
        
        assert len(result.codeword) == n
        assert result.iterations <= config.max_iterations
