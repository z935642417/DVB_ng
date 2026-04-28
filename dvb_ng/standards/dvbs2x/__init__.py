"""DVB-S2X standard implementation."""
from dvb_ng.core.registry import register_standard
from dvb_ng.standards.dvbs2x.config import DVBS2XConfig
from dvb_ng.standards.dvbs2x.receiver import DVBS2XReceiver

register_standard('dvbs2x', DVBS2XConfig, DVBS2XReceiver)
