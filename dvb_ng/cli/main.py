"""CLI module for DVB-ng.

Command-line interface for DVB-S2 signal reception.
"""

import sys
import click
import numpy as np
from typing import Optional

from dvb_ng.core.types import ModulationType, CodeRate, FrameType, RollOff
from dvb_ng.core.config import DVBS2Config, ConfigValidationError
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver, ReceiverError
from dvb_ng.io.iq_reader import IQReader


# Exit codes
EXIT_SUCCESS = 0
EXIT_INVALID_ARGS = 1
EXIT_PROCESSING_ERROR = 2
EXIT_NO_OUTPUT = 3


def _parse_modulation(modulation_str: str) -> ModulationType:
    """Parse modulation string to enum."""
    modulation_map = {
        'QPSK': ModulationType.QPSK,
        '8PSK': ModulationType.PSK_8,
        '16APSK': ModulationType.APSK_16,
        '32APSK': ModulationType.APSK_32,
    }
    modulation_upper = modulation_str.upper()
    if modulation_upper not in modulation_map:
        raise ValueError(f"Invalid modulation: {modulation_str}. "
                        f"Valid options: {list(modulation_map.keys())}")
    return modulation_map[modulation_upper]


def _parse_code_rate(rate_str: str) -> CodeRate:
    """Parse code rate string to enum."""
    rate_map = {
        '1/4': CodeRate.R_1_4,
        '1/3': CodeRate.R_1_3,
        '2/5': CodeRate.R_2_5,
        '1/2': CodeRate.R_1_2,
        '3/5': CodeRate.R_3_5,
        '2/3': CodeRate.R_2_3,
        '3/4': CodeRate.R_3_4,
        '4/5': CodeRate.R_4_5,
        '5/6': CodeRate.R_5_6,
        '8/9': CodeRate.R_8_9,
        '9/10': CodeRate.R_9_10,
    }
    if rate_str not in rate_map:
        raise ValueError(f"Invalid code rate: {rate_str}. "
                        f"Valid options: {list(rate_map.keys())}")
    return rate_map[rate_str]


def _parse_frame_type(frame_str: str) -> FrameType:
    """Parse frame type string to enum."""
    frame_upper = frame_str.upper()
    if frame_upper == 'NORMAL':
        return FrameType.NORMAL
    elif frame_upper == 'SHORT':
        return FrameType.SHORT
    else:
        raise ValueError(f"Invalid frame type: {frame_str}. "
                        f"Valid options: NORMAL, SHORT")


def _auto_detect_sample_rate(filepath: str) -> float:
    """Auto-detect sample rate from file metadata.
    
    For now, returns a default value. In production, this could
    read metadata from file headers or use signal analysis.
    """
    # Default sample rate: 2 Msps
    return 2e6


@click.command(name='dvbs2-receive')
@click.option('--input', '-i', 'input_file',
              required=True,
              type=click.Path(exists=True, readable=True),
              help='Input IQ data file path')
@click.option('--output', '-o', 'output_file',
              required=True,
              type=click.Path(writable=True),
              help='Output file path')
@click.option('--modulation', '-m',
              default='QPSK',
              type=str,
              help='Modulation type: QPSK, 8PSK, 16APSK, 32APSK (default: QPSK)')
@click.option('--code-rate', '-r',
              default='1/2',
              type=str,
              help='Code rate: 1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 4/5, 5/6, 8/9, 9/10 (default: 1/2)')
@click.option('--frame-type', '-f',
              default='NORMAL',
              type=str,
              help='Frame type: NORMAL, SHORT (default: NORMAL)')
@click.option('--samplerate', '-s',
              type=float,
              default=None,
              help='Sample rate in Hz (default: auto-detect)')
@click.option('--if-freq', '--if',
              default=0.0,
              type=float,
              help='IF center frequency in Hz, 0 = baseband (default: 0)')
@click.option('--verbose', '-v',
              is_flag=True,
              default=False,
              help='Enable verbose progress output')
@click.option('--standard',
              type=click.Choice(['s2', 's2x']),
              default='s2',
              help='DVB standard: s2 or s2x (default: s2)')
def cli(input_file: str,
        output_file: str,
        modulation: str,
        code_rate: str,
        frame_type: str,
        samplerate: Optional[float],
        if_freq: float,
        verbose: bool,
        standard: str):
    """DVB-S2 receiver - demodulate and decode DVB-S2 signals.
    
    Process IQ data files and output decoded binary data.
    
    Examples:
        dvbs2-receive --input data.iq --output output.bin
        dvbs2-receive -i data.iq -o output.bin -m 8PSK -r 3/4 -v
    """
    # Parse modulation
    try:
        mod_type = _parse_modulation(modulation)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    
    # Parse code rate
    try:
        rate = _parse_code_rate(code_rate)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    
    # Parse frame type
    try:
        frame = _parse_frame_type(frame_type)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    
    # Auto-detect sample rate if not provided
    if samplerate is None:
        samplerate = _auto_detect_sample_rate(input_file)
        if verbose:
            click.echo(f"Auto-detected sample rate: {samplerate/1e6:.2f} Msps", err=True)
    
    # For DVB-S2, symbol rate is typically sample_rate / 2
    # This can be adjusted based on actual signal characteristics
    symbol_rate = samplerate / 2
    
    # Select config and receiver based on standard
    if standard == 's2x':
        from dvb_ng.standards.dvbs2x.config import DVBS2XConfig
        from dvb_ng.standards.dvbs2x.receiver import DVBS2XReceiver
        config_cls = DVBS2XConfig
        receiver_cls = DVBS2XReceiver
    else:
        from dvb_ng.core.config import DVBS2Config
        config_cls = DVBS2Config
        receiver_cls = DVB_S2_Receiver

    # Create configuration
    try:
        config = config_cls(
            modulation=mod_type,
            code_rate=rate,
            rolloff=RollOff.R_0_20,
            frame_type=frame,
            symbol_rate=symbol_rate,
            sample_rate=samplerate,
            frequency=if_freq,
        )
    except ConfigValidationError as e:
        click.echo(f"Configuration error: {e}", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    
    if verbose:
        click.echo(f"Configuration:", err=True)
        click.echo(f"  Modulation: {mod_type.value}", err=True)
        click.echo(f"  Code rate: {code_rate}", err=True)
        click.echo(f"  Frame type: {frame.value}", err=True)
        click.echo(f"  Sample rate: {samplerate/1e6:.2f} Msps", err=True)
        click.echo(f"  Symbol rate: {symbol_rate/1e6:.2f} Msps", err=True)
        click.echo(f"  IF frequency: {if_freq/1e6:.2f} MHz", err=True)
    
    # Read input file
    if verbose:
        click.echo(f"Reading input file: {input_file}", err=True)
    
    try:
        reader = IQReader()
        iq_data = reader.read_int16_iq(input_file)
        
        if verbose:
            click.echo(f"Read {len(iq_data)} IQ samples", err=True)
    except Exception as e:
        click.echo(f"Error reading input file: {e}", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    
    # Check minimum signal length
    min_samples = int(samplerate / symbol_rate) * 100  # At least 100 symbols
    if len(iq_data) < min_samples:
        click.echo(f"Error: Input signal too short ({len(iq_data)} samples). "
                  f"Need at least {min_samples} samples.", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    
    # Initialize receiver
    if verbose:
        click.echo("Initializing receiver...", err=True)
    
    try:
        receiver = receiver_cls(config=config)
    except ReceiverError as e:
        click.echo(f"Receiver error: {e}", err=True)
        sys.exit(EXIT_INVALID_ARGS)
    except Exception as e:
        click.echo(f"Error initializing receiver: {e}", err=True)
        sys.exit(EXIT_PROCESSING_ERROR)
    
    # Process signal
    if verbose:
        click.echo("Processing signal...", err=True)
    
    try:
        result = receiver.process(iq_data, if_frequency=if_freq)
    except ReceiverError as e:
        click.echo(f"Processing error: {e}", err=True)
        sys.exit(EXIT_PROCESSING_ERROR)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(EXIT_PROCESSING_ERROR)
    
    # Get results
    symbols = result.get('symbols', np.array([]))
    snr_db = result.get('snr_db', 0.0)
    num_symbols = result.get('num_symbols', len(symbols))
    
    if verbose:
        click.echo(f"Processed {num_symbols} symbols", err=True)
        click.echo(f"Estimated SNR: {snr_db:.1f} dB", err=True)
    
    # Write output
    try:
        # For now, output the symbols as complex64
        # In full implementation, this would be the decoded BBFrame data
        symbols.astype(np.complex64).tofile(output_file)
        
        if verbose:
            click.echo(f"Output written to: {output_file}", err=True)
    except Exception as e:
        click.echo(f"Error writing output file: {e}", err=True)
        sys.exit(EXIT_PROCESSING_ERROR)
    
    # Success
    if verbose:
        click.echo("Processing complete.", err=True)
    
    sys.exit(EXIT_SUCCESS)


def main():
    """Entry point for CLI."""
    cli()


if __name__ == '__main__':
    main()
