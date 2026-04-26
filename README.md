# DVB-ng

A Python library for DVB signal demodulation and decoding.

## Features

- DVB-S2 demodulation and decoding
- Support for 16-bit IQ and 16-bit real IF signals
- Pipeline-based architecture
- Python 3.8+ compatible

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```python
from dvb_ng.io.iq_reader import IQReader
from dvb_ng.standards.dvbs2.demodulator import DVBS2Demodulator

# Read IQ data
reader = IQReader()
iq_data = reader.read_int16_iq("signal.iq")

# Demodulate DVB-S2 signal
demod = DVBS2Demodulator()
ts_stream = demod.demodulate(iq_data)
```

## Development

Run tests:
```bash
pytest tests/ -v
```

## License

MIT
