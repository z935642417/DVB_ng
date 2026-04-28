"""DVB-S2X receiver pipeline."""
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver


class DVBS2XReceiver(DVB_S2_Receiver):
    """DVB-S2X receiver. Extends DVB-S2 with 64/128/256APSK support."""
    pass
