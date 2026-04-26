"""DSP module for signal processing."""

from dvb_ng.dsp.ddc import DigitalDownConverter
from dvb_ng.dsp.rrc_filter import RRCFilter, design_rrc_filter
from dvb_ng.dsp.timing_recovery import (
    GardnerTimingRecovery,
    Interpolator,
    calculate_timing_error,
)
from dvb_ng.dsp.carrier_recovery import (
    CostasLoop,
    estimate_frequency_offset,
    correct_frequency_offset,
)

__all__ = [
    # DDC
    'DigitalDownConverter',
    # RRC Filter
    'RRCFilter',
    'design_rrc_filter',
    # Timing Recovery
    'GardnerTimingRecovery',
    'Interpolator',
    'calculate_timing_error',
    # Carrier Recovery
    'CostasLoop',
    'estimate_frequency_offset',
    'correct_frequency_offset',
]
