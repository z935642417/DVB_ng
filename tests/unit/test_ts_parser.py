"""Tests for MPEG-TS parser.

Tests for BBFrame to MPEG-TS packet extraction.
"""

import numpy as np
import pytest

from dvb_ng.transport.ts_parser import TSParser, TSParserError
from dvb_ng.framing.bbframe import BBFrameAssembler, BBFrameHeader
from dvb_ng.core.types import FrameType


class TestTSParserCreation:
    """Tests for TS parser creation."""
    
    def test_parser_creation(self):
        """Test TS parser can be created."""
        parser = TSParser()
        assert parser is not None
    
    def test_parser_default_sync_byte(self):
        """Test parser uses default MPEG sync byte 0x47."""
        parser = TSParser()
        assert parser.sync_byte == 0x47
    
    def test_parser_custom_sync_byte(self):
        """Test parser can use custom sync byte."""
        parser = TSParser(sync_byte=0xAA)
        assert parser.sync_byte == 0xAA


class TestBBFrameHeaderParsing:
    """Tests for BBFrame header parsing."""
    
    def test_parse_header_from_bytes(self):
        """Test parsing BBFrame header from bytes."""
        parser = TSParser()
        
        # Create a valid BBFrame header (10 bytes)
        # MATYPE-1: 0x00 (TS, single, CCM, no ISSY, no NPD, RO=0)
        # MATYPE-2: 0x00 (ISI=0)
        # UPL: 0x00BC (188 * 8 = 1504 bits = 0x05E0 in bits)
        # DFL: 0x0008 (8 bits for 1 byte)
        # SYNC: 0x47
        # SYNCD: 0x0000
        # CRC-8: calculated
        header_bytes = bytes([
            0x00,  # MATYPE-1
            0x00,  # MATYPE-2
            0x05, 0xE0,  # UPL = 1504 bits (188 bytes * 8)
            0x00, 0x08,  # DFL = 8 bits (1 byte)
            0x47,  # SYNC
            0x00, 0x00,  # SYNCD
            0x00,  # CRC-8 (placeholder, will be calculated)
        ])
        
        # Calculate and set CRC-8
        crc8 = parser._calculate_crc8(header_bytes[:9])
        header_bytes = header_bytes[:9] + bytes([crc8])
        
        header = parser._parse_bbframe_header(header_bytes)
        
        assert header['upl'] == 1504  # 188 bytes * 8 bits
        assert header['dfl'] == 8     # 8 bits
        assert header['sync'] == 0x47
    
    def test_parse_header_invalid_length(self):
        """Test parsing header with invalid length raises error."""
        parser = TSParser()
        
        with pytest.raises(TSParserError):
            parser._parse_bbframe_header(bytes([0x00] * 5))  # Too short


class TestTSPacketExtraction:
    """Tests for TS packet extraction from BBFrame."""
    
    def test_extract_single_ts_packet(self):
        """Test extracting single TS packet from BBFrame."""
        parser = TSParser()
        
        # Create BBFrame with 1 TS packet (188 bytes)
        ts_packet = bytes([0x47] + list(range(0x00, 0xBB)))  # 188 bytes
        
        # Create BBFrame using assembler
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=ts_packet)
        
        # Extract TS packets
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        assert len(ts_packets) == 1
        assert ts_packets[0][0] == 0x47  # Sync byte
        assert len(ts_packets[0]) == 188
    
    def test_extract_multiple_ts_packets(self):
        """Test extracting multiple TS packets from BBFrame."""
        parser = TSParser()
        
        # Create BBFrame with 2 TS packets (376 bytes)
        ts_packets_data = bytes([0x47] + list(range(0x00, 0xBB))) * 2  # 376 bytes
        
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=ts_packets_data)
        
        # Extract TS packets
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        assert len(ts_packets) == 2
        for packet in ts_packets:
            assert len(packet) == 188
            assert packet[0] == 0x47
    
    def test_extract_ts_with_partial_packet(self):
        """Test extracting TS packets with partial packet at end."""
        parser = TSParser()
        
        # Create BBFrame with 1.5 TS packets (282 bytes)
        data = bytes([0x47] + list(range(0x00, 0xBB)))  # First full packet
        data += bytes([0x47] + list(range(0x10, 0x86)))  # Partial packet (112 bytes)
        
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=data)
        
        # Extract TS packets
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        # Should get 1 complete packet
        assert len(ts_packets) == 1
        assert len(ts_packets[0]) == 188
    
    def test_empty_payload(self):
        """Test handling of empty payload."""
        parser = TSParser()
        
        # Create BBFrame with no data
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=b'')
        
        # Extract TS packets
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        assert len(ts_packets) == 0


class TestSyncByteValidation:
    """Tests for sync byte validation."""
    
    def test_validate_correct_sync_byte(self):
        """Test validation passes for correct sync byte."""
        parser = TSParser()
        
        ts_packet = bytes([0x47] + [0x00] * 187)
        assert parser._validate_sync_byte(ts_packet) is True
    
    def test_validate_incorrect_sync_byte(self):
        """Test validation fails for incorrect sync byte."""
        parser = TSParser()
        
        ts_packet = bytes([0x48] + [0x00] * 187)  # Wrong sync byte
        assert parser._validate_sync_byte(ts_packet) is False
    
    def test_validate_sync_byte_wrong_length(self):
        """Test validation fails for wrong packet length."""
        parser = TSParser()
        
        ts_packet = bytes([0x47] + [0x00] * 100)  # Too short
        assert parser._validate_sync_byte(ts_packet) is False


class TestTSPacketStructure:
    """Tests for TS packet structure."""
    
    def test_ts_packet_header_structure(self):
        """Test TS packet header structure parsing."""
        parser = TSParser()
        
        # Create TS packet with known header
        # Sync: 0x47
        # PID: 0x0100 (bits 8-23)
        # Scrambling: 00 (bits 6-7 of byte 3)
        # Adaptation: 01 (bits 4-5 of byte 3) - payload only
        # Counter: 0000 (bits 0-3 of byte 3)
        ts_packet = bytes([
            0x47,        # Sync byte
            0x01,        # PID high + error indicator
            0x00,        # PID low
            0x10,        # Scrambling (00), Adaptation (01), Counter (0000)
        ]) + bytes([0x00] * 184)  # Payload
        
        header = parser.parse_ts_header(ts_packet)
        
        assert header['sync'] == 0x47
        assert header['pid'] == 0x0100
        assert header['adaptation_control'] == 0x01


class TestCRC8:
    """Tests for CRC-8 calculation."""
    
    def test_crc8_calculation(self):
        """Test CRC-8 calculation."""
        parser = TSParser()
        
        data = bytes([0x00, 0x00, 0x05, 0xE0, 0x00, 0x08, 0x47, 0x00, 0x00])
        crc = parser._calculate_crc8(data)
        
        # CRC should be a single byte
        assert 0 <= crc <= 255
    
    def test_crc8_verification(self):
        """Test CRC-8 verification."""
        parser = TSParser()
        
        # Create data with known CRC
        data = bytes([0x00, 0x00, 0x05, 0xE0, 0x00, 0x08, 0x47, 0x00, 0x00])
        crc = parser._calculate_crc8(data)
        
        # Verify CRC on data + CRC
        full_data = data + bytes([crc])
        assert parser._verify_crc8(full_data) is True
    
    def test_crc8_invalid(self):
        """Test CRC-8 detects invalid data."""
        parser = TSParser()
        
        # Create data with wrong CRC
        data = bytes([0x00, 0x00, 0x05, 0xE0, 0x00, 0x08, 0x47, 0x00, 0x00])
        crc = parser._calculate_crc8(data)
        
        # Corrupt data
        full_data = bytes([0xFF]) + data[1:] + bytes([crc])
        assert parser._verify_crc8(full_data) is False


class TesTSPayloadBoundaries:
    """Tests for payload boundary conditions."""
    
    def test_minimum_payload(self):
        """Test with minimum payload (1 byte)."""
        parser = TSParser()
        
        # Create BBFrame with 1 byte payload
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=b'\x47')
        
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        # Not enough for a full TS packet
        assert len(ts_packets) == 0
    
    def test_maximum_payload_normal_frame(self):
        """Test with maximum payload for normal frame."""
        parser = TSParser()
        
        # Create BBFrame with many TS packets
        num_packets = 100
        ts_data = bytes([0x47] + list(range(0x00, 0xBB))) * num_packets
        
        assembler = BBFrameAssembler(frame_type=FrameType.NORMAL)
        frame_bits = assembler.assemble_frame(data_bytes=ts_data)
        
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        # Should extract as many complete packets as possible
        assert len(ts_packets) > 0
        for packet in ts_packets:
            assert len(packet) == 188
            assert packet[0] == 0x47
    
    def test_payload_not_multiple_of_188(self):
        """Test payload that is not multiple of 188 bytes."""
        parser = TSParser()
        
        # Create payload of 300 bytes (1 full packet + 112 bytes)
        ts_data = bytes([0x47] + list(range(0x00, 0xBB)))  # 188 bytes
        ts_data += bytes([0x47] + list(range(0x00, 0x6F)))  # 112 bytes (partial)
        
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=ts_data)
        
        ts_packets = parser.extract_ts_packets(frame_bits)
        
        # Should get 1 complete packet
        assert len(ts_packets) == 1
        assert len(ts_packets[0]) == 188


class TestBBFrameRoundtrip:
    """Tests for BBFrame roundtrip with TS packets."""
    
    def test_roundtrip_single_packet(self):
        """Test assemble/disassemble roundtrip with single TS packet."""
        parser = TSParser()
        
        # Original TS packet
        original_packet = bytes([0x47, 0x01, 0x02, 0x03] + list(range(0x04, 0xBC)))
        
        # Assemble BBFrame
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=original_packet)
        
        # Extract TS packets
        extracted_packets = parser.extract_ts_packets(frame_bits)
        
        assert len(extracted_packets) == 1
        assert extracted_packets[0] == original_packet
    
    def test_roundtrip_multiple_packets(self):
        """Test assemble/disassemble roundtrip with multiple TS packets."""
        parser = TSParser()
        
        # Original TS packets
        packet1 = bytes([0x47, 0x01, 0x00, 0x00] + [0xAA] * 184)
        packet2 = bytes([0x47, 0x02, 0x00, 0x00] + [0xBB] * 184)
        original_data = packet1 + packet2
        
        # Assemble BBFrame
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=original_data)
        
        # Extract TS packets
        extracted_packets = parser.extract_ts_packets(frame_bits)
        
        assert len(extracted_packets) == 2
        assert extracted_packets[0] == packet1
        assert extracted_packets[1] == packet2


class TestTSErrorHandling:
    """Tests for error handling."""
    
    def test_invalid_frame_length(self):
        """Test error on invalid frame length."""
        parser = TSParser()
        
        # Create invalid frame (wrong length)
        invalid_frame = np.zeros(1000, dtype=np.uint8)
        
        with pytest.raises(TSParserError):
            parser.extract_ts_packets(invalid_frame)
    
    def test_corrupted_header(self):
        """Test handling of corrupted BBFrame header."""
        parser = TSParser()
        
        # Create BBFrame and corrupt header
        assembler = BBFrameAssembler(frame_type=FrameType.SHORT)
        frame_bits = assembler.assemble_frame(data_bytes=b'\x47' + bytes(187))
        
        # Corrupt first byte of header
        frame_bits[0] = 1 - frame_bits[0]
        
        # Should still extract (header parsing is lenient)
        ts_packets = parser.extract_ts_packets(frame_bits)
        assert len(ts_packets) == 1
