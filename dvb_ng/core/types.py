"""Type definitions for dvb-ng.

Compatible with Python 3.8+ (uses typing module, not | operator).
"""

from typing import NewType
from enum import Enum
import numpy as np


# Type aliases for signal data
IQSample = NewType("IQSample", np.ndarray)  # Complex64 array
Symbol = NewType("Symbol", np.ndarray)  # Complex64 array after demod
BitLLR = NewType("BitLLR", np.ndarray)  # Float32 array of LLR values


class ModulationType(Enum):
    """DVB-S2 modulation types."""
    QPSK = "QPSK"
    PSK_8 = "8PSK"
    APSK_16 = "16APSK"
    APSK_32 = "32APSK"
    APSK_64 = "64APSK"    # DVB-S2X
    APSK_128 = "128APSK"  # DVB-S2X
    APSK_256 = "256APSK"  # DVB-S2X


class CodeRate(Enum):
    """DVB-S2 code rates."""
    R_1_4 = (1, 4)
    R_1_3 = (1, 3)
    R_2_5 = (2, 5)
    R_1_2 = (1, 2)
    R_3_5 = (3, 5)
    R_2_3 = (2, 3)
    R_3_4 = (3, 4)
    R_4_5 = (4, 5)
    R_5_6 = (5, 6)
    R_8_9 = (8, 9)
    R_9_10 = (9, 10)
    
    def __init__(self, numerator: int, denominator: int):
        self.numerator = numerator
        self.denominator = denominator
        self.rate = numerator / denominator


class RollOff(Enum):
    """DVB-S2 roll-off factors."""
    R_0_05 = 0.05   # DVB-S2X
    R_0_10 = 0.10   # DVB-S2X
    R_0_15 = 0.15   # DVB-S2X
    R_0_20 = 0.20
    R_0_25 = 0.25
    R_0_35 = 0.35


class FrameType(Enum):
    """DVB-S2 frame types."""
    SHORT = "short"  # 16200 bits
    NORMAL = "normal"  # 64800 bits


# Constants
DVB_S2_FECFRAME_SHORT = 16200
DVB_S2_FECFRAME_NORMAL = 64800
DVB_S2_PLHEADER_LENGTH = 90  # symbols
