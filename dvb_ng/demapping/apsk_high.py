"""High-order APSK constellations for DVB-S2X (64/128/256APSK)."""
import numpy as np
from typing import Tuple
from dvb_ng.core.types import CodeRate

_64APSK_GAMMA = {
    CodeRate.R_3_4: (0.420, 0.675, 0.895),
    CodeRate.R_4_5: (0.414, 0.667, 0.889),
    CodeRate.R_5_6: (0.410, 0.660, 0.883),
    CodeRate.R_8_9: (0.406, 0.654, 0.878),
    CodeRate.R_9_10: (0.402, 0.648, 0.872),
}
_128APSK_GAMMA = {
    CodeRate.R_3_4: (0.420, 0.675, 0.895),
    CodeRate.R_4_5: (0.414, 0.667, 0.889),
    CodeRate.R_5_6: (0.410, 0.660, 0.883),
    CodeRate.R_8_9: (0.406, 0.654, 0.878),
}
_256APSK_GAMMA = {
    CodeRate.R_3_4: (0.420, 0.675, 0.895),
    CodeRate.R_4_5: (0.414, 0.667, 0.889),
    CodeRate.R_5_6: (0.410, 0.660, 0.883),
}


def _normalize_power(points):
    pwr = np.abs(points) ** 2
    avg = np.mean(pwr)
    if avg > 0:
        points = points / np.sqrt(avg)
    return np.array(points, dtype=np.complex64)


def get_64apsk_constellation(code_rate):
    g1, g2, g3 = _64APSK_GAMMA.get(code_rate, (0.414, 0.667, 0.889))
    pts, bits = [], []
    for idx, a in enumerate([45, 135, 225, 315]):
        pts.append(g1 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, 0, 0, 0, 0])
    for idx, a in enumerate(np.arange(0, 360, 30)):
        pts.append(g2 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, 0, 0, 1])
    for idx, a in enumerate(np.arange(0, 360, 18)):
        pts.append(g3 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, 1, 0])
    for idx, a in enumerate(np.arange(0, 360, 360.0 / 28)):
        pts.append(1.0 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, (idx >> 4) & 1, 1])
    return _normalize_power(np.array(pts)), np.array(bits, dtype=np.uint8)


def get_128apsk_constellation(code_rate):
    g1, g2, g3 = _128APSK_GAMMA.get(code_rate, (0.414, 0.667, 0.889))
    pts, bits = [], []
    for idx, a in enumerate([45, 135, 225, 315]):
        pts.append(g1 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, 0, 0, 0, 0, 0])
    for idx, a in enumerate(np.arange(0, 360, 18)):
        pts.append(g2 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, 0, 0, 1])
    for idx, a in enumerate(np.arange(0, 360, 5)):
        pts.append(g3 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, (idx >> 4) & 1, (idx >> 5) & 1, 0])
    for idx, a in enumerate(np.arange(0, 360, 11.25)):
        pts.append(1.0 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, (idx >> 4) & 1, 1, 0])
    return _normalize_power(np.array(pts)), np.array(bits, dtype=np.uint8)


def get_256apsk_constellation(code_rate):
    g1, g2, g3 = _256APSK_GAMMA.get(code_rate, (0.414, 0.667, 0.889))
    g4 = 0.95
    pts, bits = [], []
    for idx, a in enumerate([45, 135, 225, 315]):
        pts.append(g1 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, 0, 0, 0, 0, 0, 0])
    for idx, a in enumerate(np.arange(0, 360, 18)):
        pts.append(g2 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, 0, 0, 0, 1])
    for idx, a in enumerate(np.arange(0, 360, 4.5)):
        pts.append(g3 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, (idx >> 4) & 1, (idx >> 5) & 1, 0, 0])
    for idx, a in enumerate(np.arange(0, 360, 360.0 / 112)):
        pts.append(g4 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, (idx >> 4) & 1, (idx >> 5) & 1, (idx >> 6) & 1, 0])
    for idx, a in enumerate(np.arange(0, 360, 9)):
        pts.append(1.0 * np.exp(1j * a * np.pi / 180))
        bits.append([(idx >> 0) & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1, (idx >> 4) & 1, 1, 0, 0])
    return _normalize_power(np.array(pts)), np.array(bits, dtype=np.uint8)
