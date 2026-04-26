"""BBFrame (Base-Band Frame) assembler for DVB-S2.

BBFrame is the basic transport unit in DVB-S2, containing:
    - BBHeader (10 bytes): Control and synchronization information
    - Data field: User data (MPEG packets or generic data)
    - Padding: Optional padding for short data

BBHeader structure (80 bits):
    - MATYPE (16 bits): Transmission type and mode
        * TS/GS (2 bits): 00=TS, 01=GS, 10=reserved, 11=reserved
        * SIS/MIS (1 bit): 0=single, 1=multiple
        * CCM/ACM (1 bit): 0=CCM, 1=ACM
        * ISSYI (1 bit): Input stream synchronization indicator
        * NPD (1 bit): Null packet deletion active
        * RO (2 bits): Roll-off factor (00=0.35, 01=0.25, 10=0.20)
        * ISI (8 bits): Input stream identifier (if MIS=1)
    - UPL (16 bits): User packet length in bits
    - DFL (16 bits): Data field length in bits
    - SYNC (8 bits): Copy of user packet sync byte
    - SYNCD (16 bits): Distance to first sync byte
    - CRC-8 (8 bits): Header error protection

Frame lengths after LDPC encoding:
    - Normal frame: 64800 bits
    - Short frame: 16200 bits
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from dvb_ng.core.types import FrameType


class BBFrameType(Enum):
    """BBFrame type."""
    NORMAL = "normal"
    SHORT = "short"


@dataclass
class BBFrameHeader:
    """BBFrame header structure.
    
    Attributes:
        ts_gs: Transport stream (0) or generic stream (1)
        sis_mis: Single (0) or multiple (1) input stream
        ccm_acm: Constant (0) or adaptive (1) coding modulation
        issyi: ISSY active flag
        npd: Null packet deletion flag
        ro: Roll-off factor (0=0.35, 1=0.25, 2=0.20)
        upl: User packet length in bits
        dfl: Data field length in bits
        sync: Sync byte value
        syncd: Distance to first sync byte
    """
    ts_gs: int = 0
    sis_mis: int = 0
    ccm_acm: int = 0
    issyi: int = 0
    npd: int = 0
    ro: int = 0
    upl: int = 188 * 8  # Default MPEG TS packet length
    dfl: int = 0
    sync: int = 0x47  # Default MPEG sync byte
    syncd: int = 0
    
    def to_bytes(self) -> bytes:
        """Serialize header to 10 bytes.
        
        Returns:
            10-byte header
        """
        # Build MATYPE byte 1
        matype1 = (
            (self.ts_gs & 0x03) << 6 |
            (self.sis_mis & 0x01) << 5 |
            (self.ccm_acm & 0x01) << 4 |
            (self.issyi & 0x01) << 3 |
            (self.npd & 0x01) << 2 |
            (self.ro & 0x03)
        )
        
        # ISI (input stream identifier) - 0 for single stream
        matype2 = 0x00
        
        # UPL (user packet length in bits)
        upl_high = (self.upl >> 8) & 0xFF
        upl_low = self.upl & 0xFF
        
        # DFL (data field length in bits)
        dfl_high = (self.dfl >> 8) & 0xFF
        dfl_low = self.dfl & 0xFF
        
        # SYNC byte
        sync_byte = self.sync & 0xFF
        
        # SYNCD (distance to first sync byte)
        syncd_high = (self.syncd >> 8) & 0xFF
        syncd_low = self.syncd & 0xFF
        
        # Calculate CRC-8
        header_bytes = bytes([
            matype1, matype2,
            upl_high, upl_low,
            dfl_high, dfl_low,
            sync_byte,
            syncd_high, syncd_low,
        ])
        crc8 = self._calculate_crc8(header_bytes)
        
        return header_bytes + bytes([crc8])
    
    @staticmethod
    def _calculate_crc8(data: bytes) -> int:
        """Calculate CRC-8 for header.
        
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
    
    @classmethod
    def from_bytes(cls, data: bytes) -> 'BBFrameHeader':
        """Parse header from bytes.
        
        Args:
            data: 10-byte header
        
        Returns:
            Parsed BBFrameHeader
        """
        if len(data) != 10:
            raise ValueError(f"Header must be 10 bytes, got {len(data)}")
        
        matype1 = data[0]
        # matype2 = data[1]  # ISI, not used for single stream
        
        ts_gs = (matype1 >> 6) & 0x03
        sis_mis = (matype1 >> 5) & 0x01
        ccm_acm = (matype1 >> 4) & 0x01
        issyi = (matype1 >> 3) & 0x01
        npd = (matype1 >> 2) & 0x01
        ro = matype1 & 0x03
        
        upl = (data[2] << 8) | data[3]
        dfl = (data[4] << 8) | data[5]
        sync_byte = data[6]
        syncd = (data[7] << 8) | data[8]
        # crc8 = data[9]  # Could verify CRC here
        
        return cls(
            ts_gs=ts_gs,
            sis_mis=sis_mis,
            ccm_acm=ccm_acm,
            issyi=issyi,
            npd=npd,
            ro=ro,
            upl=upl,
            dfl=dfl,
            sync=sync_byte,
            syncd=syncd,
        )


class BBFrameAssembler:
    """BBFrame assembler and disassembler.
    
    Handles assembly of BBFrames from user data and disassembly
    back to user data.
    
    Attributes:
        frame_type: Normal or short frame
        frame_length_bits: Total frame length in bits
    """
    
    # Frame lengths after LDPC encoding
    _FRAME_LENGTHS = {
        FrameType.NORMAL: 64800,
        FrameType.SHORT: 16200,
    }
    
    def __init__(
        self,
        frame_type: FrameType = FrameType.NORMAL,
        ts_gs: int = 0,
        sis_mis: int = 0,
        ccm_acm: int = 0,
    ):
        """Initialize BBFrame assembler.
        
        Args:
            frame_type: Normal or short frame
            ts_gs: Transport stream (0) or generic stream (1)
            sis_mis: Single (0) or multiple (1) input stream
            ccm_acm: Constant (0) or adaptive (1) coding modulation
        """
        self.frame_type = frame_type
        self.frame_length_bits = self._FRAME_LENGTHS[frame_type]
        self._ts_gs = ts_gs
        self._sis_mis = sis_mis
        self._ccm_acm = ccm_acm
    
    def assemble_frame(
        self,
        data_bytes: bytes,
        sync_byte: int = 0x47,
    ) -> np.ndarray:
        """Assemble BBFrame from user data.
        
        Args:
            data_bytes: User data bytes
            sync_byte: Sync byte value (default 0x47 for MPEG)
        
        Returns:
            BBFrame as bit array
        """
        # Convert data to bits
        data_bits = np.unpackbits(np.frombuffer(data_bytes, dtype=np.uint8))
        
        # Calculate data field length (accounting for header)
        header_bits = 10 * 8  # 10 bytes * 8 bits
        max_data_bits = self.frame_length_bits - header_bits
        
        # Truncate data if too long
        if len(data_bits) > max_data_bits:
            data_bits = data_bits[:max_data_bits]
        
        dfl = len(data_bits)  # Data field length in bits
        
        # Create header
        header = BBFrameHeader(
            ts_gs=self._ts_gs,
            sis_mis=self._sis_mis,
            ccm_acm=self._ccm_acm,
            upl=188 * 8,  # Default MPEG packet length
            dfl=dfl,
            sync=sync_byte,
            syncd=0,
        )
        
        # Serialize header to bits
        header_bytes = header.to_bytes()
        header_bits_array = np.unpackbits(np.frombuffer(header_bytes, dtype=np.uint8))
        
        # Pad data to fill frame if needed
        total_used_bits = len(header_bits_array) + len(data_bits)
        padding_needed = self.frame_length_bits - total_used_bits
        
        if padding_needed > 0:
            padding = np.zeros(padding_needed, dtype=np.uint8)
            frame_bits = np.concatenate([header_bits_array, data_bits, padding])
        else:
            frame_bits = np.concatenate([header_bits_array, data_bits])
        
        return frame_bits.astype(np.uint8)
    
    def disassemble_frame(
        self,
        frame: np.ndarray,
    ) -> Tuple[BBFrameHeader, bytes]:
        """Disassemble BBFrame to user data.
        
        Args:
            frame: BBFrame as bit array
        
        Returns:
            Tuple of (header, data_bytes)
        
        Raises:
            ValueError: If frame length is invalid
        """
        if len(frame) != self.frame_length_bits:
            raise ValueError(
                f"Frame length {len(frame)} doesn't match expected "
                f"{self.frame_length_bits}"
            )
        
        # Extract header bits (first 80 bits = 10 bytes)
        header_bits = frame[:80]
        header_bytes = np.packbits(header_bits).tobytes()
        
        # Parse header
        header = BBFrameHeader.from_bytes(header_bytes)
        
        # Extract data field
        data_bits = frame[80:80 + header.dfl]
        
        # Convert to bytes
        # Pad to multiple of 8 if needed
        if len(data_bits) % 8 != 0:
            padding = 8 - (len(data_bits) % 8)
            data_bits = np.concatenate([data_bits, np.zeros(padding, dtype=np.uint8)])
        
        data_bytes = np.packbits(data_bits).tobytes()
        
        # Trim to actual data length (DFL is in bits, convert to bytes)
        actual_data_bytes = header.dfl // 8
        if header.dfl % 8 != 0:
            actual_data_bytes += 1
        
        data_bytes = data_bytes[:actual_data_bytes]
        
        return header, data_bytes


# Export
__all__ = [
    'BBFrameAssembler',
    'BBFrameHeader',
    'BBFrameType',
]