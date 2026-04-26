"""Tests for type definitions - Python 3.8 compatible."""

import numpy as np
import pytest
from typing import List

from dvb_ng.core.types import (
    IQSample,
    Symbol,
    BitLLR,
    ModulationType,
    CodeRate,
    RollOff,
)


def test_iq_sample_creation():
    """Test IQSample type alias works with numpy arrays."""
    samples = np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64)
    # IQSample is just a type alias, so this should work
    iq_data: IQSample = samples
    assert iq_data.dtype == np.complex64
    assert len(iq_data) == 2


def test_symbol_creation():
    """Test Symbol type alias."""
    symbols = np.array([0.5 + 0.5j, -0.5 - 0.5j], dtype=np.complex64)
    sym_data: Symbol = symbols
    assert sym_data.dtype == np.complex64


def test_bit_llr_creation():
    """Test BitLLR type alias."""
    llrs = np.array([1.5, -2.3, 0.8], dtype=np.float32)
    llr_data: BitLLR = llrs
    assert llr_data.dtype == np.float32


def test_modulation_type_enum():
    """Test ModulationType enum values."""
    assert ModulationType.QPSK.value == "QPSK"
    assert ModulationType.PSK_8.value == "8PSK"
    assert ModulationType.APSK_16.value == "16APSK"
    assert ModulationType.APSK_32.value == "32APSK"


def test_code_rate_enum():
    """Test CodeRate enum values."""
    assert CodeRate.R_1_4.numerator == 1
    assert CodeRate.R_1_4.denominator == 4
    assert CodeRate.R_9_10.rate == 0.9


def test_rolloff_enum():
    """Test RollOff enum values."""
    assert RollOff.R_0_20.value == 0.20
    assert RollOff.R_0_25.value == 0.25
    assert RollOff.R_0_35.value == 0.35


def test_frame_type_enum():
    """Test FrameType enum values."""
    from dvb_ng.core.types import FrameType
    assert FrameType.SHORT.value == "short"
    assert FrameType.NORMAL.value == "normal"
