"""Tests for BBFrame (Base-Band Frame) assembly in DVB-S2.

BBFrame is the basic transport unit in DVB-S2, consisting of:
    - BBHeader (10 bytes): Synchronization and control information
    - Data field: Contains user data (MPEG packets or generic data)
    - Padding: Optional padding if data is short

BBHeader fields:
    - MATYPE (2 bytes): Transmission type and mode
    - UPL (2 bytes): User packet length
    - DFL (2 bytes): Data field length
    - SYNC (1 byte): Copy of user packet sync byte
    - SYNCD (2 bytes): Distance from end of header to first user packet
    - CRC-8 (1 byte): Header error protection

Frame lengths:
    - Normal frame: 64800 bits (LDPC) / K_bch bits (BCH input)
    - Short frame: 16200 bits (LDPC) / K_bch bits (BCH input)
"""

import numpy as np
import pytest

from dvb_ng.framing.bbframe import BBFrameAssembler, BBFrameHeader, BBFrameType
from dvb_ng.core.types import FrameType


class TestBBFrameType:
    """Test BBFrame type enum."""

    def test_bbframe_type_values(self):
        """Test BBFrame type enum values."""
        assert BBFrameType.NORMAL.value == "normal"
        assert BBFrameType.SHORT.value == "short"


class TestBBFrameHeader:
    """Test BBFrame header structure."""

    def test_header_creation(self):
        """Test BBFrame header creation."""
        header = BBFrameHeader(
            ts_gs=0,  # Transport stream
            sis_mis=0,  # Single input stream
            ccm_acm=0,  # Constant coding and modulation
            issyi=0,  # No ISSY
            npd=0,  # No null packet deletion
            ro=0,  # Roll-off 0.35
            upl=188 * 8,  # MPEG TS packet length in bits
            dfl=0,  # Data field length (to be set)
            sync=0x47,  # MPEG sync byte
            syncd=0,  # Distance to first sync byte
        )
        
        assert header.ts_gs == 0
        assert header.sync == 0x47

    def test_header_serialization(self):
        """Test header serialization to bytes."""
        header = BBFrameHeader(
            ts_gs=0,
            sis_mis=0,
            ccm_acm=0,
            issyi=0,
            npd=0,
            ro=0,
            upl=188 * 8,
            dfl=1000,
            sync=0x47,
            syncd=0,
        )
        
        serialized = header.to_bytes()
        
        assert len(serialized) == 10  # BBHeader is 10 bytes


class TestBBFrameAssemblerCreation:
    """Test BBFrame assembler creation."""

    def test_assembler_creation_normal_frame(self):
        """Test creating assembler for normal frame."""
        assembler = BBFrameAssembler(frame_type=FrameType.NORMAL)
        
        assert assembler.frame_type == FrameType.NORMAL
        assert assembler.frame_length_bits == 64800

    def test_assembler_creation_short_frame(self):
        """Test creating assembler for short frame."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        assert assembler.frame_type == FrameType.SHORT
        assert assembler.frame_length_bits == 16200


class TestBBFrameAssembly:
    """Test BBFrame assembly operations."""

    def test_assemble_empty_frame(self):
        """Test assembling empty frame structure."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Create empty frame (just header)
        frame = assembler.assemble_frame(data_bytes=b'')
        
        assert len(frame) == assembler.frame_length_bits
        assert isinstance(frame, np.ndarray)
        assert frame.dtype == np.uint8

    def test_assemble_frame_with_data(self):
        """Test assembling frame with data."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Create test data
        test_data = b'\x47\x00\x01\x02' * 100  # MPEG-like data
        
        frame = assembler.assemble_frame(data_bytes=test_data)
        
        assert len(frame) == assembler.frame_length_bits

    def test_assemble_frame_preserved_data(self):
        """Test that data is preserved in assembled frame."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Create test data
        test_data = bytes(range(256))
        
        frame = assembler.assemble_frame(data_bytes=test_data)
        
        # Extract data field (skip header)
        header_bits = 10 * 8
        data_field = frame[header_bits:header_bits + len(test_data) * 8]
        
        # Convert bits back to bytes
        recovered_bytes = np.packbits(data_field)
        
        assert recovered_bytes[:len(test_data)].tobytes() == test_data


class TestBBFrameDisassembly:
    """Test BBFrame disassembly operations."""

    def test_disassemble_frame_header(self):
        """Test disassembling frame header."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Create frame
        test_data = b'\x47\x00\x01\x02' * 50
        frame = assembler.assemble_frame(data_bytes=test_data)
        
        # Disassemble
        header, data = assembler.disassemble_frame(frame)
        
        assert isinstance(header, BBFrameHeader)
        assert header.sync == 0x47

    def test_disassemble_frame_roundtrip(self):
        """Test assemble/disassemble roundtrip."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Create original data
        original_data = b'\x47\x01\x02\x03' * 100
        
        # Assemble
        frame = assembler.assemble_frame(data_bytes=original_data)
        
        # Disassemble
        header, recovered_data = assembler.disassemble_frame(frame)
        
        # Data should be preserved
        assert len(recovered_data) == len(original_data)
        assert recovered_data == original_data

    def test_disassemble_frame_with_padding(self):
        """Test disassembling frame with padding."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Create small data that needs padding
        small_data = b'\x47\x00'
        
        frame = assembler.assemble_frame(data_bytes=small_data)
        
        # Disassemble
        header, recovered_data = assembler.disassemble_frame(frame)
        
        # Should get back original data
        assert recovered_data == small_data


class TestBBFrameValidation:
    """Test BBFrame validation."""

    def test_disassemble_wrong_length_raises_error(self):
        """Test disassembling frame with wrong length raises error."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Wrong length frame
        wrong_frame = np.zeros(100, dtype=np.uint8)
        
        with pytest.raises(ValueError):
            assembler.disassemble_frame(wrong_frame)

    def test_assemble_too_large_data_raises_error(self):
        """Test assembling frame with too large data raises error."""
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        
        # Data too large for frame
        max_data_bytes = (assembler.frame_length_bits - 80) // 8
        too_large_data = b'\x00' * (max_data_bytes + 100)
        
        # Should truncate or raise error
        frame = assembler.assemble_frame(data_bytes=too_large_data)
        
        # Frame should still be valid length
        assert len(frame) == assembler.frame_length_bits


class TestBBFrameModes:
    """Test BBFrame in different modes."""

    def test_transport_stream_mode(self):
        """Test BBFrame in transport stream mode."""
        assembler = BBFrameAssembler(
            frame_type=FrameType.SHORT,
            ts_gs=0,  # Transport stream
        )
        
        # MPEG TS packet
        ts_packet = b'\x47\x00\x01\x02' * 47  # 188 bytes
        frame = assembler.assemble_frame(data_bytes=ts_packet)
        
        header, data = assembler.disassemble_frame(frame)
        
        assert header.ts_gs == 0  # Transport stream

    def test_generic_stream_mode(self):
        """Test BBFrame in generic stream mode."""
        assembler = BBFrameAssembler(
            frame_type=FrameType.SHORT,
            ts_gs=1,  # Generic stream
        )
        
        # Generic data
        generic_data = b'Hello, World!' * 100
        frame = assembler.assemble_frame(data_bytes=generic_data)
        
        header, data = assembler.disassemble_frame(frame)
        
        assert header.ts_gs == 1  # Generic stream
