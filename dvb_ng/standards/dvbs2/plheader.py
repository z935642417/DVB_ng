"""DVB-S2 PLHEADER (Physical Layer Header) parser.

Implements the PLHEADER generation and parsing as defined in DVB-S2 specification:
- PL Header = 90 symbols (SOF + PLSC)
- SOF (Start of Frame): 26 symbols of fixed pattern
- PLSC (Physical Layer Signalling Code): 64 symbols encoding MODCOD info
  - Encodes 7 bits: MODCOD (5) + Frame Type (1) + Pilots (1)
  - Uses (64,7) linear block code
"""

import numpy as np
from enum import Enum
from typing import Tuple

from dvb_ng.core.types import ModulationType, CodeRate, FrameType


class MODCOD(Enum):
    """DVB-S2 MODCOD enumeration.

    MODCOD values 0-27 as defined in DVB-S2 specification.
    Each MODCOD specifies a modulation and code rate combination.
    """
    QPSK_1_4 = 0
    QPSK_1_3 = 1
    QPSK_2_5 = 2
    QPSK_1_2 = 3
    QPSK_3_5 = 4
    QPSK_2_3 = 5
    QPSK_3_4 = 6
    QPSK_4_5 = 7
    QPSK_5_6 = 8
    QPSK_8_9 = 9
    QPSK_9_10 = 10
    PSK8_3_5 = 11
    PSK8_2_3 = 12
    PSK8_3_4 = 13
    PSK8_5_6 = 14
    PSK8_8_9 = 15
    PSK8_9_10 = 16
    APSK16_2_3 = 17
    APSK16_3_4 = 18
    APSK16_4_5 = 19
    APSK16_5_6 = 20
    APSK16_8_9 = 21
    APSK16_9_10 = 22
    APSK32_3_4 = 23
    APSK32_4_5 = 24
    APSK32_5_6 = 25
    APSK32_8_9 = 26
    APSK32_9_10 = 27

    def to_modulation_code_rate(self) -> Tuple[ModulationType, CodeRate]:
        """Convert MODCOD to modulation type and code rate.

        Returns:
            Tuple of (ModulationType, CodeRate)
        """
        mapping = {
            MODCOD.QPSK_1_4: (ModulationType.QPSK, CodeRate.R_1_4),
            MODCOD.QPSK_1_3: (ModulationType.QPSK, CodeRate.R_1_3),
            MODCOD.QPSK_2_5: (ModulationType.QPSK, CodeRate.R_2_5),
            MODCOD.QPSK_1_2: (ModulationType.QPSK, CodeRate.R_1_2),
            MODCOD.QPSK_3_5: (ModulationType.QPSK, CodeRate.R_3_5),
            MODCOD.QPSK_2_3: (ModulationType.QPSK, CodeRate.R_2_3),
            MODCOD.QPSK_3_4: (ModulationType.QPSK, CodeRate.R_3_4),
            MODCOD.QPSK_4_5: (ModulationType.QPSK, CodeRate.R_4_5),
            MODCOD.QPSK_5_6: (ModulationType.QPSK, CodeRate.R_5_6),
            MODCOD.QPSK_8_9: (ModulationType.QPSK, CodeRate.R_8_9),
            MODCOD.QPSK_9_10: (ModulationType.QPSK, CodeRate.R_9_10),
            MODCOD.PSK8_3_5: (ModulationType.PSK_8, CodeRate.R_3_5),
            MODCOD.PSK8_2_3: (ModulationType.PSK_8, CodeRate.R_2_3),
            MODCOD.PSK8_3_4: (ModulationType.PSK_8, CodeRate.R_3_4),
            MODCOD.PSK8_5_6: (ModulationType.PSK_8, CodeRate.R_5_6),
            MODCOD.PSK8_8_9: (ModulationType.PSK_8, CodeRate.R_8_9),
            MODCOD.PSK8_9_10: (ModulationType.PSK_8, CodeRate.R_9_10),
            MODCOD.APSK16_2_3: (ModulationType.APSK_16, CodeRate.R_2_3),
            MODCOD.APSK16_3_4: (ModulationType.APSK_16, CodeRate.R_3_4),
            MODCOD.APSK16_4_5: (ModulationType.APSK_16, CodeRate.R_4_5),
            MODCOD.APSK16_5_6: (ModulationType.APSK_16, CodeRate.R_5_6),
            MODCOD.APSK16_8_9: (ModulationType.APSK_16, CodeRate.R_8_9),
            MODCOD.APSK16_9_10: (ModulationType.APSK_16, CodeRate.R_9_10),
            MODCOD.APSK32_3_4: (ModulationType.APSK_32, CodeRate.R_3_4),
            MODCOD.APSK32_4_5: (ModulationType.APSK_32, CodeRate.R_4_5),
            MODCOD.APSK32_5_6: (ModulationType.APSK_32, CodeRate.R_5_6),
            MODCOD.APSK32_8_9: (ModulationType.APSK_32, CodeRate.R_8_9),
            MODCOD.APSK32_9_10: (ModulationType.APSK_32, CodeRate.R_9_10),
        }
        return mapping[self]

    @classmethod
    def from_modulation_code_rate(cls, modulation: ModulationType, code_rate: CodeRate) -> 'MODCOD':
        """Convert modulation type and code rate to MODCOD.

        Args:
            modulation: Modulation type
            code_rate: Code rate

        Returns:
            MODCOD enum value

        Raises:
            ValueError: If the combination is not valid
        """
        mapping = {
            (ModulationType.QPSK, CodeRate.R_1_4): cls.QPSK_1_4,
            (ModulationType.QPSK, CodeRate.R_1_3): cls.QPSK_1_3,
            (ModulationType.QPSK, CodeRate.R_2_5): cls.QPSK_2_5,
            (ModulationType.QPSK, CodeRate.R_1_2): cls.QPSK_1_2,
            (ModulationType.QPSK, CodeRate.R_3_5): cls.QPSK_3_5,
            (ModulationType.QPSK, CodeRate.R_2_3): cls.QPSK_2_3,
            (ModulationType.QPSK, CodeRate.R_3_4): cls.QPSK_3_4,
            (ModulationType.QPSK, CodeRate.R_4_5): cls.QPSK_4_5,
            (ModulationType.QPSK, CodeRate.R_5_6): cls.QPSK_5_6,
            (ModulationType.QPSK, CodeRate.R_8_9): cls.QPSK_8_9,
            (ModulationType.QPSK, CodeRate.R_9_10): cls.QPSK_9_10,
            (ModulationType.PSK_8, CodeRate.R_3_5): cls.PSK8_3_5,
            (ModulationType.PSK_8, CodeRate.R_2_3): cls.PSK8_2_3,
            (ModulationType.PSK_8, CodeRate.R_3_4): cls.PSK8_3_4,
            (ModulationType.PSK_8, CodeRate.R_5_6): cls.PSK8_5_6,
            (ModulationType.PSK_8, CodeRate.R_8_9): cls.PSK8_8_9,
            (ModulationType.PSK_8, CodeRate.R_9_10): cls.PSK8_9_10,
            (ModulationType.APSK_16, CodeRate.R_2_3): cls.APSK16_2_3,
            (ModulationType.APSK_16, CodeRate.R_3_4): cls.APSK16_3_4,
            (ModulationType.APSK_16, CodeRate.R_4_5): cls.APSK16_4_5,
            (ModulationType.APSK_16, CodeRate.R_5_6): cls.APSK16_5_6,
            (ModulationType.APSK_16, CodeRate.R_8_9): cls.APSK16_8_9,
            (ModulationType.APSK_16, CodeRate.R_9_10): cls.APSK16_9_10,
            (ModulationType.APSK_32, CodeRate.R_3_4): cls.APSK32_3_4,
            (ModulationType.APSK_32, CodeRate.R_4_5): cls.APSK32_4_5,
            (ModulationType.APSK_32, CodeRate.R_5_6): cls.APSK32_5_6,
            (ModulationType.APSK_32, CodeRate.R_8_9): cls.APSK32_8_9,
            (ModulationType.APSK_32, CodeRate.R_9_10): cls.APSK32_9_10,
        }
        key = (modulation, code_rate)
        if key not in mapping:
            raise ValueError(f"Invalid MODCOD combination: {modulation.value} with {code_rate.name}")
        return mapping[key]


class SOFGenerator:
    """Generator for DVB-S2 SOF (Start of Frame) pattern.

    SOF consists of 26 symbols with a fixed pattern for frame synchronization.
    """

    # SOF pattern as defined in DVB-S2 specification
    # 26 symbols representing a specific synchronization pattern
    # The pattern alternates between +1 and -1 (BPSK modulated)
    _SOF_PATTERN = np.array([
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # First 10 symbols
        1, 1, 1, 1, 1, 1, 1, 1,          # Next 8 symbols (unmodulated-like)
        1, -1, 1, -1, -1, 1, -1, 1       # Last 8 symbols (BPSK modulated)
    ], dtype=np.float32)

    @classmethod
    def generate(cls) -> np.ndarray:
        """Generate the SOF pattern.

        Returns:
            Array of 26 BPSK symbols (±1)
        """
        return cls._SOF_PATTERN.copy()


class PLSCCoder:
    """DVB-S2 PLSC (Physical Layer Signalling Code) encoder.

    Encodes 7 bits of information into 64 BPSK symbols:
    - MODCOD (5 bits): Modulation and code rate
    - Frame type (1 bit): 0=Normal, 1=Short
    - Pilots (1 bit): 0=Off, 1=On

    Uses a (64,7) linear block code with orthogonal basis vectors.
    """

    def __init__(self):
        """Initialize coder with orthogonal basis vectors."""
        # Generate 7 orthogonal basis vectors for (64,7) code
        # Using Walsh-Hadamard-like patterns for orthogonality
        self._basis_vectors = self._generate_basis_vectors()

    def _generate_basis_vectors(self) -> np.ndarray:
        """Generate 7 orthogonal basis vectors for the code.

        Returns:
            7x64 matrix where each row is a basis vector
        """
        basis = np.zeros((7, 64), dtype=np.uint8)

        # Use patterns that ensure orthogonality and uniqueness
        # Each basis vector has 32 ones and 32 zeros (balanced)

        # b0: alternating every 1 bit
        basis[0] = np.tile([0, 1], 32)

        # b1: alternating every 2 bits
        basis[1] = np.tile([0, 0, 1, 1], 16)

        # b2: alternating every 4 bits
        basis[2] = np.tile([0, 0, 0, 0, 1, 1, 1, 1], 8)

        # b3: alternating every 8 bits
        basis[3] = np.tile([0]*8 + [1]*8, 4)

        # b4: alternating every 16 bits
        basis[4] = np.tile([0]*16 + [1]*16, 2)

        # b5: first half 0, second half 1
        basis[5, :32] = 0
        basis[5, 32:] = 1

        # b6: pattern that ensures uniqueness
        basis[6] = np.tile([0, 0, 1, 1, 0, 1, 0, 1], 8)

        return basis

    def encode(self, modcod: MODCOD, frame_type: FrameType, pilots: bool = False) -> np.ndarray:
        """Encode PLSC information into 64 BPSK symbols.

        Args:
            modcod: MODCOD value (0-27)
            frame_type: Frame type (NORMAL or SHORT)
            pilots: Whether pilot symbols are used

        Returns:
            Array of 64 BPSK symbols (±1)
        """
        # Build 7-bit information vector
        info_bits = np.zeros(7, dtype=np.uint8)

        # MODCOD (5 bits, LSB first)
        modcod_value = modcod.value
        for i in range(5):
            info_bits[i] = (modcod_value >> i) & 1

        # Frame type (1 bit): 0=Normal, 1=Short
        info_bits[5] = 0 if frame_type == FrameType.NORMAL else 1

        # Pilots (1 bit): 0=Off, 1=On
        info_bits[6] = 1 if pilots else 0

        # Encode: codeword = sum(info_bits[i] * basis[i]) mod 2
        codeword = np.zeros(64, dtype=np.uint8)
        for i in range(7):
            if info_bits[i] == 1:
                codeword = (codeword + self._basis_vectors[i]) % 2

        # Convert to BPSK symbols: 0 -> +1, 1 -> -1
        symbols = np.where(codeword == 0, 1.0, -1.0).astype(np.float32)

        return symbols


class PLSCDecoder:
    """DVB-S2 PLSC decoder.

    Decodes 64 BPSK symbols back to MODCOD, frame type, and pilots info.
    Uses correlation-based decoding for the (64,7) linear code.
    """

    def __init__(self):
        """Initialize decoder with all possible codewords."""
        self._coder = PLSCCoder()
        self._codeword_table = self._build_codeword_table()

    def _build_codeword_table(self) -> dict:
        """Build lookup table of all valid codewords.

        Returns:
            Dictionary mapping codeword tuple to (modcod, frame_type, pilots)
        """
        table = {}
        for modcod in MODCOD:
            for frame_type in [FrameType.NORMAL, FrameType.SHORT]:
                for pilots in [True, False]:
                    symbols = self._coder.encode(modcod, frame_type, pilots)
                    # Convert symbols to bits: +1 -> 0, -1 -> 1
                    bits = tuple(np.where(symbols > 0, 0, 1).astype(np.uint8))
                    table[bits] = (modcod, frame_type, pilots)
        return table

    def decode(self, symbols: np.ndarray) -> Tuple[MODCOD, FrameType, bool]:
        """Decode PLSC symbols to MODCOD information.

        Args:
            symbols: Array of 64 BPSK symbols (±1)

        Returns:
            Tuple of (MODCOD, FrameType, pilots)

        Raises:
            ValueError: If input length is not 64
        """
        if len(symbols) != 64:
            raise ValueError(f"Expected 64 symbols, got {len(symbols)}")

        # Convert symbols to bits: +1 -> 0, -1 -> 1
        received_bits = tuple(np.where(symbols > 0, 0, 1).astype(np.uint8))

        # Find best match in codeword table using correlation
        best_match = None
        best_correlation = -1

        for codeword_bits, (modcod, frame_type, pilots) in self._codeword_table.items():
            # Calculate correlation (number of matching bits)
            correlation = sum(1 for a, b in zip(received_bits, codeword_bits) if a == b)

            if correlation > best_correlation:
                best_correlation = correlation
                best_match = (modcod, frame_type, pilots)

        return best_match


class PLHeaderParser:
    """DVB-S2 PLHEADER parser.

    Combines SOF and PLSC for complete PLHEADER generation and parsing.
    PLHEADER = SOF (26 symbols) + PLSC (64 symbols) = 90 symbols total
    """

    def __init__(self):
        """Initialize parser with coder and decoder."""
        self._plsc_coder = PLSCCoder()
        self._plsc_decoder = PLSCDecoder()
        self._sof_pattern = SOFGenerator.generate()

    def encode(self, modcod: MODCOD, frame_type: FrameType, pilots: bool = False) -> np.ndarray:
        """Encode complete PLHEADER.

        Args:
            modcod: MODCOD value
            frame_type: Frame type
            pilots: Whether pilots are enabled

        Returns:
            Array of 90 symbols (SOF + PLSC)
        """
        sof = SOFGenerator.generate()
        plsc = self._plsc_coder.encode(modcod, frame_type, pilots)

        return np.concatenate([sof, plsc])

    def decode(self, header: np.ndarray) -> Tuple[MODCOD, FrameType, bool]:
        """Decode PLHEADER to extract MODCOD information.

        Args:
            header: Array of 90 symbols (SOF + PLSC)

        Returns:
            Tuple of (MODCOD, FrameType, pilots)

        Raises:
            ValueError: If input length is not 90
        """
        if len(header) != 90:
            raise ValueError(f"Expected 90 symbols, got {len(header)}")

        # Extract PLSC (last 64 symbols)
        plsc = header[26:]

        return self._plsc_decoder.decode(plsc)

    def _correlate_sof(self, signal: np.ndarray) -> float:
        """Compute correlation with SOF pattern.

        Args:
            signal: Input signal (should be 26 symbols)

        Returns:
            Normalized correlation value (-1 to 1)
        """
        if len(signal) != 26:
            return 0.0

        # Compute normalized correlation
        sof = self._sof_pattern
        correlation = np.corrcoef(signal.real, sof)[0, 1]

        if np.isnan(correlation):
            return 0.0

        return float(correlation)
