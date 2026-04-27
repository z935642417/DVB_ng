"""MPEG-TS parser for extracting packets from BBFrames.

BBFrame structure (DVB-S2 standard):
    MATYPE-1 (8 bits) | MATYPE-2 (8 bits) | UPL (16 bits) | 
    DFL (16 bits) | SYNC (8 bits) | SYNCD (16 bits) | CRC-8 (8 bits) | 
    PAYLOAD (variable)
    
Total header: 10 bytes (80 bits)
    
MPEG-TS packet structure:
    188 bytes per packet
    Byte 1: Sync Byte = 0x47
    Bytes 2-4: Packet header (PID, etc.)
    Bytes 5-188: Payload
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


class TSParserError(ValueError):
    """Raised when TS parsing operation fails."""
    pass


@dataclass
class BBFrameHeader:
    """BBFrame header structure."""
    ts_gs: int
    sis_mis: int
    ccm_acm: int
    issyi: int
    npd: int
    ro: int
    upl: int  # User packet length in bits
    dfl: int  # Data field length in bits
    sync: int  # Sync byte value
    syncd: int  # Distance to first sync byte


@dataclass
class TSPacketHeader:
    """MPEG-TS packet header structure."""
    sync: int
    pid: int
    scrambling_control: int
    adaptation_control: int
    continuity_counter: int
    has_adaptation: bool
    has_payload: bool


class TSParser:
    """Parser for extracting MPEG-TS packets from BBFrames.
    
    Handles BBFrame to TS packet conversion including:
    - BBFrame header parsing
    - Payload extraction
    - TS packet boundary detection
    - Sync byte validation
    """
    
    # Frame lengths in bits
    BBHEADER_LENGTH = 80  # 10 bytes
    TS_PACKET_SIZE = 188  # bytes
    TS_PACKET_SIZE_BITS = TS_PACKET_SIZE * 8
    
    def __init__(self, sync_byte: int = 0x47):
        """Initialize TS parser.
        
        Args:
            sync_byte: Expected sync byte value (default 0x47 for MPEG-TS)
        """
        self.sync_byte = sync_byte
    
    def extract_ts_packets(self, frame_bits: np.ndarray) -> List[bytes]:
        """Extract MPEG-TS packets from BBFrame.
        
        Args:
            frame_bits: BBFrame as bit array
            
        Returns:
            List of TS packets (each 188 bytes)
            
        Raises:
            TSParserError: If frame format is invalid
        """
        # Validate frame length
        if len(frame_bits) not in [16200, 64800]:
            raise TSParserError(
                f"Invalid frame length {len(frame_bits)}. "
                f"Expected 16200 (short) or 64800 (normal) bits."
            )
        
        # Parse BBFrame header
        header_bits = frame_bits[:self.BBHEADER_LENGTH]
        header_bytes = np.packbits(header_bits).tobytes()
        header_dict = self._parse_bbframe_header(header_bytes)
        
        # Extract payload
        payload_start = self.BBHEADER_LENGTH
        payload_end = payload_start + header_dict['dfl']
        payload_bits = frame_bits[payload_start:payload_end]
        
        # Convert payload bits to bytes
        payload_bytes = np.packbits(payload_bits).tobytes()
        
        # Extract complete TS packets
        ts_packets = []
        offset = 0
        
        while offset + self.TS_PACKET_SIZE <= len(payload_bytes):
            packet = payload_bytes[offset:offset + self.TS_PACKET_SIZE]
            
            # Validate sync byte
            if self._validate_sync_byte(packet):
                ts_packets.append(packet)
            else:
                # Skip to next potential sync byte
                next_sync = self._find_next_sync(payload_bytes, offset + 1)
                if next_sync is None:
                    break
                offset = next_sync
                continue
            
            offset += self.TS_PACKET_SIZE
        
        return ts_packets
    
    def _parse_bbframe_header(self, header_bytes: bytes) -> Dict:
        """Parse BBFrame header from bytes.
        
        Args:
            header_bytes: 10-byte BBFrame header
            
        Returns:
            Dictionary with header fields
            
        Raises:
            TSParserError: If header is invalid
        """
        if len(header_bytes) != 10:
            raise TSParserError(
                f"Header must be 10 bytes, got {len(header_bytes)}"
            )
        
        matype1 = header_bytes[0]
        # matype2 = header_bytes[1]  # ISI, not used for single stream
        
        # Parse MATYPE-1
        ts_gs = (matype1 >> 6) & 0x03
        sis_mis = (matype1 >> 5) & 0x01
        ccm_acm = (matype1 >> 4) & 0x01
        issyi = (matype1 >> 3) & 0x01
        npd = (matype1 >> 2) & 0x01
        ro = matype1 & 0x03
        
        # Parse UPL (user packet length in bits)
        upl = (header_bytes[2] << 8) | header_bytes[3]
        
        # Parse DFL (data field length in bits)
        dfl = (header_bytes[4] << 8) | header_bytes[5]
        
        # Parse sync byte
        sync = header_bytes[6]
        
        # Parse SYNCD (distance to first sync byte)
        syncd = (header_bytes[7] << 8) | header_bytes[8]
        
        # CRC-8 at header_bytes[9] - could verify here
        
        return {
            'ts_gs': ts_gs,
            'sis_mis': sis_mis,
            'ccm_acm': ccm_acm,
            'issyi': issyi,
            'npd': npd,
            'ro': ro,
            'upl': upl,
            'dfl': dfl,
            'sync': sync,
            'syncd': syncd,
        }
    
    def _validate_sync_byte(self, packet: bytes) -> bool:
        """Validate TS packet sync byte.
        
        Args:
            packet: Potential TS packet
            
        Returns:
            True if valid, False otherwise
        """
        if len(packet) != self.TS_PACKET_SIZE:
            return False
        
        return packet[0] == self.sync_byte
    
    def _find_next_sync(self, data: bytes, start: int) -> Optional[int]:
        """Find next potential sync byte position.
        
        Args:
            data: Data to search
            start: Starting offset
            
        Returns:
            Offset of next sync byte, or None if not found
        """
        for i in range(start, len(data) - self.TS_PACKET_SIZE + 1):
            if data[i] == self.sync_byte:
                return i
        return None
    
    def parse_ts_header(self, packet: bytes) -> Dict:
        """Parse MPEG-TS packet header.
        
        Args:
            packet: 188-byte TS packet
            
        Returns:
            Dictionary with header fields
        """
        if len(packet) != self.TS_PACKET_SIZE:
            raise TSParserError(f"TS packet must be 188 bytes, got {len(packet)}")
        
        sync = packet[0]
        
        # PID is split across bytes 2-3
        # Byte 2: 0 | 1 | b12 | b11 | b10 | b9 | b8 | b7
        # Byte 3: b6 | b5 | b4 | b3 | b2 | b1 | b0 | x
        pid = ((packet[1] & 0x1F) << 8) | packet[2]
        
        # Adaptation field control
        scrambling_control = (packet[3] >> 6) & 0x03
        adaptation_control = (packet[3] >> 4) & 0x03
        continuity_counter = packet[3] & 0x0F
        
        has_adaptation = adaptation_control in [0x02, 0x03]
        has_payload = adaptation_control in [0x01, 0x03]
        
        return {
            'sync': sync,
            'pid': pid,
            'scrambling_control': scrambling_control,
            'adaptation_control': adaptation_control,
            'continuity_counter': continuity_counter,
            'has_adaptation': has_adaptation,
            'has_payload': has_payload,
        }
    
    def _calculate_crc8(self, data: bytes) -> int:
        """Calculate CRC-8 for data.
        
        Uses DVB-S2 CRC-8 polynomial: x^8 + x^7 + x^6 + x^4 + x^2 + 1
        
        Args:
            data: Input bytes
            
        Returns:
            CRC-8 value
        """
        crc = 0x00
        polynomial = 0xD5  # CRC-8 polynomial
        
        for byte in data:
            crc ^= byte
            for _ in range(8):
                if crc & 0x80:
                    crc = ((crc << 1) ^ polynomial) & 0xFF
                else:
                    crc = (crc << 1) & 0xFF
        
        return crc
    
    def _verify_crc8(self, data_with_crc: bytes) -> bool:
        """Verify CRC-8 on data including CRC byte.
        
        Args:
            data_with_crc: Data bytes including CRC byte at end
            
        Returns:
            True if CRC is valid
        """
        if len(data_with_crc) < 2:
            return False
        
        data = data_with_crc[:-1]
        expected_crc = data_with_crc[-1]
        
        calculated_crc = self._calculate_crc8(data)
        
        return calculated_crc == expected_crc
    
    def extract_raw_ts_stream(self, frame_bits: np.ndarray) -> bytes:
        """Extract raw TS bytes from BBFrame without packet boundaries.
        
        Args:
            frame_bits: BBFrame as bit array
            
        Returns:
            Raw payload bytes
        """
        # Parse BBFrame header
        header_bits = frame_bits[:self.BBHEADER_LENGTH]
        header_bytes = np.packbits(header_bits).tobytes()
        header_dict = self._parse_bbframe_header(header_bytes)
        
        # Extract payload
        payload_start = self.BBHEADER_LENGTH
        payload_end = payload_start + header_dict['dfl']
        payload_bits = frame_bits[payload_start:payload_end]
        
        # Convert payload bits to bytes
        payload_bytes = np.packbits(payload_bits).tobytes()
        
        return payload_bytes
