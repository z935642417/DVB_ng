"""DVB-S2 standard implementation."""
from dvb_ng.core.registry import register_standard
from dvb_ng.core.config import DVBS2Config
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver

register_standard('dvbs2', DVBS2Config, DVB_S2_Receiver)
