"""DVB-S2 receiver pipeline.

Complete receive chain implementation:
  IQ samples → DDC → RRC → Timing Recovery → Carrier Recovery 
  → Demapper → Deinterleaver → LDPC → BCH → BBFrame
"""

import numpy as np
from typing import Optional, Union, Dict, Any, List

from dvb_ng.core.types import (
    ModulationType, CodeRate, RollOff, FrameType,
    DVB_S2_FECFRAME_SHORT, DVB_S2_FECFRAME_NORMAL
)
from dvb_ng.core.base import BaseDemodulator
from dvb_ng.core.config import DVBS2Config

from dvb_ng.dsp.ddc import DigitalDownConverter
from dvb_ng.dsp.rrc_filter import RRCFilter
from dvb_ng.dsp.timing_recovery import GardnerTimingRecovery
from dvb_ng.dsp.carrier_recovery import CostasLoop

from dvb_ng.demapping.demapper import Demapper

from dvb_ng.fec.bit_deinterleaver import BitDeinterleaver
from dvb_ng.fec.ldpc_decoder import LDPCDecoder, LDPCMatrix, LDPCCodeParameters
from dvb_ng.fec.ldpc_matrix import LDPCMatrix
from dvb_ng.fec.bch import BCHDecoder, BCHCodeParameters

from dvb_ng.framing.bbframe import BBFrameAssembler, BBFrameHeader
from dvb_ng.transport.ts_parser import TSParser


class ReceiverError(ValueError):
    """Raised when receiver operation fails."""
    pass


class DVB_S2_Receiver(BaseDemodulator):
    """DVB-S2 receiver pipeline.
    
    Implements the complete receive chain for DVB-S2 signals:
    
    1. DDC (Digital Down Converter): IF to baseband conversion
    2. RRC Matched Filter: Pulse shaping / matched filtering
    3. Timing Recovery: Symbol synchronization (Gardner)
    4. Carrier Recovery: Phase/frequency synchronization (Costas)
    5. Demapper: Symbol to LLR conversion
    6. Bit Deinterleaver: Reverse bit interleaving
    7. LDPC Decoder: Error correction
    8. BCH Decoder: Additional error correction (pass-through)
    9. BBFrame Assembly: Frame reconstruction
    
    Attributes:
        config: DVB-S2 configuration
        symbol_rate: Symbol rate in symbols/second
        sample_rate: Sample rate in samples/second
    """
    
    def __init__(self, config: DVBS2Config):
        """Initialize DVB-S2 receiver.
        
        Args:
            config: DVB-S2 configuration
            
        Raises:
            ReceiverError: If config is invalid
        """
        if config is None:
            raise ReceiverError("Configuration is required")
        
        self.config = config
        self.symbol_rate = config.symbol_rate
        self.sample_rate = config.sample_rate
        
        if self.symbol_rate is None or self.sample_rate is None:
            raise ReceiverError("Symbol rate and sample rate must be specified")
        
        # Calculate samples per symbol
        self.sps = int(self.sample_rate / self.symbol_rate)
        if self.sps < 2:
            raise ReceiverError(
                f"Sample rate ({self.sample_rate}) must be at least "
                f"2x symbol rate ({self.symbol_rate})"
            )
        
        # Initialize pipeline components
        self._init_components()
        
        # Statistics
        self._samples_processed = 0
        self._frames_decoded = 0
        self._frames_failed = 0
    
    def _init_components(self):
        """Initialize all pipeline components."""
        # DDC for IF processing
        self.ddc = DigitalDownConverter(sample_rate=self.sample_rate)
        
        # RRC matched filter
        self.rrc_filter = RRCFilter(
            sample_rate=self.sample_rate,
            symbol_rate=self.symbol_rate,
            rolloff=self.config.rolloff,
            span=8,
        )
        
        # Timing recovery
        self.timing_recovery = GardnerTimingRecovery(
            sps=self.sps,
            loop_bandwidth=0.01,
            damping=0.707,
        )
        
        # Carrier recovery
        self.carrier_recovery = CostasLoop(
            modulation=self.config.modulation,
            sample_rate=self.symbol_rate,  # After timing recovery
            loop_bandwidth=0.01,
            damping=0.707,
        )
        
        # Demapper
        self.demapper = Demapper(modulation=self.config.modulation)
        
        # Bit deinterleaver
        self.deinterleaver = BitDeinterleaver(
            modulation=self.config.modulation
        )
        
        # LDPC decoder
        frame_length = (DVB_S2_FECFRAME_SHORT 
                       if self.config.frame_type == FrameType.SHORT 
                       else DVB_S2_FECFRAME_NORMAL)
        
        ldpc_params = LDPCCodeParameters(
            frame_type=self.config.frame_type,
            code_rate=self.config.code_rate,
        )
        self.ldpc_decoder = LDPCDecoder(params=ldpc_params)
        
        # BCH decoder (pass-through for now)
        bch_params = BCHCodeParameters.get_parameters(
            frame_type=self.config.frame_type,
            code_rate=self.config.code_rate,
        )
        self.bch_decoder = BCHDecoder(params=bch_params)
        
        # TS parser for extracting MPEG-TS packets
        self.ts_parser = TSParser(sync_byte=0x47)
        
        # BBFrame assembler
        self.bbframe_assembler = BBFrameAssembler(frame_type=self.config.frame_type)
    
    def _stage_ddc(
        self, 
        signal: np.ndarray, 
        if_frequency: float = 0.0
    ) -> np.ndarray:
        """DDC stage: Convert IF to baseband.
        
        Args:
            signal: Input signal (real IF or complex baseband)
            if_frequency: IF center frequency (0 for already baseband)
            
        Returns:
            Complex baseband signal
        """
        if if_frequency == 0 and np.iscomplexobj(signal):
            # Already complex baseband
            return signal.astype(np.complex64)
        
        if not np.iscomplexobj(signal):
            # Real IF signal - convert to complex baseband
            baseband = self.ddc.process_if_signal(
                if_signal=signal,
                if_frequency=if_frequency,
                output_rate=self.sample_rate,
                bandwidth=self.symbol_rate * (1 + self.config.rolloff.value),
            )
        else:
            # Complex signal with frequency offset
            baseband = self.ddc.frequency_shift(signal, -if_frequency)
        
        return baseband.astype(np.complex64)
    
    def _stage_matched_filter(self, signal: np.ndarray) -> np.ndarray:
        """Matched filter stage: RRC filtering.
        
        Args:
            signal: Complex baseband signal
            
        Returns:
            Filtered signal
        """
        return self.rrc_filter.matched_filter(signal)
    
    def _stage_timing_recovery(self, signal: np.ndarray) -> np.ndarray:
        """Timing recovery stage: Symbol synchronization.
        
        Args:
            signal: Filtered signal at sample rate
            
        Returns:
            Recovered symbols at symbol rate
        """
        # Reset timing recovery state
        self.timing_recovery.reset()
        
        # Process block
        symbols = self.timing_recovery.process_block(signal)
        
        return symbols.astype(np.complex64)
    
    def _stage_carrier_recovery(self, symbols: np.ndarray) -> np.ndarray:
        """Carrier recovery stage: Phase/frequency synchronization.
        
        Args:
            symbols: Recovered symbols
            
        Returns:
            Phase-corrected symbols
        """
        # Reset carrier recovery state
        self.carrier_recovery.reset()
        
        # Process block
        corrected = self.carrier_recovery.process_block(symbols)
        
        return corrected.astype(np.complex64)
    
    def _stage_demapper(
        self, 
        symbols: np.ndarray, 
        soft: bool = True,
        snr_db: float = 10.0
    ) -> np.ndarray:
        """Demapper stage: Symbol to bit/LLR conversion.
        
        Args:
            symbols: Phase-corrected symbols
            soft: True for soft decision (LLR), False for hard
            snr_db: Signal-to-noise ratio in dB (for soft decision)
            
        Returns:
            Bits (hard) or LLR values (soft)
        """
        if soft:
            # Convert SNR to noise variance
            # SNR = 10*log10(signal_power / noise_power)
            # Assuming unit power signal: noise_power = 10^(-SNR/10)
            sigma2 = 10 ** (-snr_db / 10.0)
            return self.demapper.demap_soft(symbols, sigma2)
        else:
            return self.demapper.demap_hard(symbols)
    
    def _stage_ldpc_decode(self, llr: np.ndarray) -> np.ndarray:
        """LDPC decode stage: Error correction.
        
        Args:
            llr: Log-likelihood ratios from demapper
            
        Returns:
            Decoded bits
        """
        result = self.ldpc_decoder.decode(llr)
        
        return result.codeword
    
    def process(
        self, 
        signal: np.ndarray,
        if_frequency: float = 0.0,
    ) -> Dict[str, Any]:
        """Process signal through complete receive chain.
        
        Args:
            signal: Input signal (real IF or complex baseband)
            if_frequency: IF center frequency (0 for baseband)
            
        Returns:
            Dictionary with processing results
            {
                'bbframes': List of BBFrame objects,
                'symbols': Recovered symbols,
                'status': Processing status
            }
            
        Raises:
            ReceiverError: If processing fails
        """
        if len(signal) == 0:
            raise ReceiverError("Input signal is empty")
        
        if len(signal) < self.sps * 10:
            raise ReceiverError(
                f"Input signal too short ({len(signal)} samples). "
                f"Need at least {self.sps * 10} samples."
            )
        
        self._samples_processed += len(signal)
        
        # Stage 1: DDC (IF to baseband)
        baseband = self._stage_ddc(signal, if_frequency)
        
        # Stage 2: Matched filter
        filtered = self._stage_matched_filter(baseband)
        
        # Stage 3: Timing recovery
        symbols = self._stage_timing_recovery(filtered)
        
        # Stage 4: Carrier recovery
        corrected = self._stage_carrier_recovery(symbols)
        
        # Stage 5: Demap to LLR
        # Estimate SNR
        snr_db = self.estimate_snr(corrected)
        llr = self._stage_demapper(corrected, soft=True, snr_db=snr_db)
        
        # Stage 6: Bit deinterleaving
        # TODO: Need proper frame synchronization first
        # For now, assume we're processing a complete frame
        
        # Stage 7: LDPC decoding
        # TODO: Frame synchronization needed
        # decoded = self._stage_ldpc_decode(llr)
        
        return {
            'symbols': corrected,
            'llr': llr,
            'snr_db': snr_db,
            'num_symbols': len(corrected),
        }
    
    def process_if(
        self, 
        if_signal: np.ndarray,
        if_frequency: float,
    ) -> Dict[str, Any]:
        """Process real IF signal.
        
        Args:
            if_signal: Real IF signal samples
            if_frequency: IF center frequency in Hz
            
        Returns:
            Processing results
        """
        return self.process(if_signal, if_frequency=if_frequency)
    
    def estimate_snr(self, symbols: np.ndarray) -> float:
        """Estimate SNR from received symbols.
        
        Uses the M2M4 method for SNR estimation:
        - M2 = E[|r|^2]
        - M4 = E[|r|^4]
        - SNR = sqrt(2*M2^2 - M4) / (M2 - sqrt(2*M2^2 - M4))
        
        Args:
            symbols: Received symbols
            
        Returns:
            Estimated SNR in dB
        """
        if len(symbols) == 0:
            return 0.0
        
        # Compute moments
        power = np.abs(symbols) ** 2
        m2 = np.mean(power)
        m4 = np.mean(power ** 2)
        
        if m2 == 0:
            return 0.0
        
        # M2M4 estimator
        # Signal power = sqrt(2*M2^2 - M4)
        # Noise power = M2 - signal_power
        signal_power_sq = 2 * m2 ** 2 - m4
        
        if signal_power_sq <= 0:
            return 0.0
        
        signal_power = np.sqrt(signal_power_sq)
        noise_power = m2 - signal_power
        
        if noise_power <= 0:
            return 100.0  # Very high SNR
        
        snr_linear = signal_power / noise_power
        snr_db = 10.0 * np.log10(snr_linear)
        
        return float(snr_db)
    
    def reset(self):
        """Reset receiver state."""
        self.timing_recovery.reset()
        self.carrier_recovery.reset()
        self._samples_processed = 0
        self._frames_decoded = 0
        self._frames_failed = 0
    
    def get_status(self) -> Dict[str, Any]:
        """Get receiver status.
        
        Returns:
            Dictionary with status information
        """
        return {
            'config': {
                'modulation': self.config.modulation.value,
                'code_rate': self.config.code_rate.name,
                'frame_type': self.config.frame_type.value,
                'rolloff': self.config.rolloff.value,
            },
            'sample_rate': self.sample_rate,
            'symbol_rate': self.symbol_rate,
            'sps': self.sps,
            'samples_processed': self._samples_processed,
            'frames_decoded': self._frames_decoded,
            'frames_failed': self._frames_failed,
            'timing_status': self.timing_recovery.get_status(),
            'carrier_status': self.carrier_recovery.get_status(),
        }
    
    def extract_ts_from_bbframe(self, bbframe_bits: np.ndarray) -> List[bytes]:
        """Extract MPEG-TS packets from BBFrame.
        
        Args:
            bbframe_bits: BBFrame as bit array
            
        Returns:
            List of TS packets (each 188 bytes)
        """
        return self.ts_parser.extract_ts_packets(bbframe_bits)
    
    def process_to_ts(
        self,
        signal: np.ndarray,
        if_frequency: float = 0.0,
    ) -> Dict[str, Any]:
        """Process signal through receive chain and extract TS packets.
        
        This is a convenience method that processes the signal and attempts
        to extract MPEG-TS packets from the result.
        
        Args:
            signal: Input signal (real IF or complex baseband)
            if_frequency: IF center frequency (0 for baseband)
            
        Returns:
            Dictionary with processing results including:
            {
                'ts_packets': List of TS packets,
                'num_ts_packets': Number of packets extracted,
                'ts_bytes': Raw TS bytes,
                'symbols': Recovered symbols,
                'snr_db': Estimated SNR,
            }
        """
        # Process through receive chain
        result = self.process(signal, if_frequency=if_frequency)
        
        # For now, we return the raw results without TS extraction
        # since full frame synchronization is needed for proper TS extraction
        # In a complete implementation, this would:
        # 1. Decode LDPC/BCH to get BBFrame bits
        # 2. Extract TS packets from BBFrame
        
        return {
            'ts_packets': [],  # Placeholder - would be populated after frame sync
            'num_ts_packets': 0,
            'ts_bytes': b'',
            'symbols': result['symbols'],
            'snr_db': result['snr_db'],
            'num_symbols': result['num_symbols'],
            'llr': result['llr'],
        }
