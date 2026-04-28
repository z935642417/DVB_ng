# Architecture Refactoring + DVB-S2X Extension Design Spec

**Date:** 2026-04-29
**Status:** Approved, Implementing

## Overview

Refactor DVB_ng to support multiple DVB standards via abstract base classes and a registry pattern, then add DVB-S2X support.

## Phase 1: Abstract Architecture

### Core Abstractions (`dvb_ng/core/base.py`)

**BaseConfig** — dataclass + ABC:
```python
@dataclass
class BaseConfig(ABC):
    modulation: Any
    code_rate: Any
    symbol_rate: Optional[float] = None
    sample_rate: Optional[float] = None
    frequency: float = 0.0

    @abstractmethod
    def validate(self) -> None: ...
    @abstractmethod
    def is_valid_modcod(self) -> bool: ...
    @abstractmethod
    def get_bits_per_symbol(self) -> int: ...
    @abstractmethod
    def get_frame_length(self) -> int: ...
```

**BaseDemodulator** — ABC:
```python
class BaseDemodulator(ABC):
    @abstractmethod
    def process(self, signal, if_frequency: float = 0.0) -> Dict[str, Any]: ...
    @abstractmethod
    def get_status(self) -> Dict[str, Any]: ...
    @abstractmethod
    def reset(self) -> None: ...
```

### Registry (`dvb_ng/core/registry.py`)

Maps standard name → (config class, demodulator class):
```python
register_standard('dvbs2', DVBS2Config, DVB_S2_Receiver)
register_standard('dvbs2x', DVBS2XConfig, DVBS2XReceiver)
```

API: `register_standard(name, config_cls, demod_cls)`, `get_standard(name)`, `list_standards()`

### Type Extension (`dvb_ng/core/types.py`)

Add: `APSK_64`, `APSK_128`, `APSK_256` to `ModulationType`
Add: `R_0_05(0.05)`, `R_0_10(0.10)`, `R_0_15(0.15)` to `RollOff`

### Existing Class Updates

- `DVBS2Config` → inherits `BaseConfig` (dataclass inheritance, preserves all existing API)
- `DVB_S2_Receiver` → inherits `BaseDemodulator` (adds no new behavior)
- `dvb_ng/standards/dvbs2/__init__.py` → calls `register_standard('dvbs2', DVBS2Config, DVB_S2_Receiver)`

### Constraints

- No existing import paths changed
- No existing test assertions changed
- New test: `tests/unit/test_base.py` — validates BaseConfig and BaseDemodulator cannot be instantiated directly, registry operations work

## Phase 2: DVB-S2X Extension

### Configuration (`dvb_ng/standards/dvbs2x/config.py`)

`DVBS2XConfig(DVBS2Config)`:
- Overrides `is_valid_modcod()` with `DVB_S2X_VALID_MODCOD` table
- S2X MODCOD includes 64/128/256APSK with specific code rates per ETSI EN 302 307-2

Valid MODCOD for S2X (subset, rate-dependent):
- QPSK: all rates 1/4 through 9/10
- 8PSK: 3/5, 2/3, 3/4, 5/6, 8/9
- 16APSK: 2/3 through 9/10
- 32APSK: 3/4 through 9/10
- 64APSK: 3/4, 4/5, 5/6, 8/9, 9/10 (S2X extension)
- 128APSK: 3/4, 4/5, 5/6, 8/9 (S2X extension)
- 256APSK: 3/4, 4/5, 5/6 (S2X extension)

### High-Order APSK Constellations (`dvb_ng/demapping/apsk_high.py`)

Per ETSI EN 302 307-2 Annex C, Tables C.3-C.5:

**64APSK** — 4 rings: 4 + 12 + 20 + 28 points
- Ring radii: gamma1*R, gamma2*R, gamma3*R, 1.0*R (normalized to unit avg power)
- Gamma parameters depend on code_rate

**128APSK** — 4 rings: 4 + 20 + 72 + 32 points (per ETSI)
- Ring radii: gamma1*R, gamma2*R, gamma3*R, 1.0*R

**256APSK** — 4 rings: 4 + 20 + 80 + 152 points (per ETSI, or 5-ring variant)
- Ring radii: gamma1*R, gamma2*R, gamma3*R, 1.0*R

Each constellation:
- Correct gray-like bit labeling per DVB-S2X standard
- Power normalization (avg power = 1)
- DVB-S2X gamma parameter tables

### Demapper Extension (`dvb_ng/demapping/demapper.py`)

Add 64/128/256APSK cases to:
- `_init_constellation()` → delegates to APSK high init methods
- `_init_64apsk()`, `_init_128apsk()`, `_init_256apsk()`
- `_bits_per_symbol` map: 64APSK→6, 128APSK→7, 256APSK→8
- `get_bits_per_symbol()` in DVBS2XConfig

### Receiver (`dvb_ng/standards/dvbs2x/receiver.py`)

`DVBS2XReceiver(DVB_S2_Receiver)`:
- Inherits full S2 pipeline (DDC → RRC → Timing → Carrier → Demap → LDPC → BCH → BBFrame)
- Constructor validates config is DVBS2XConfig
- Registers in registry via `__init__.py`

### CLI Extension

Add `--standard` option (choices: s2/s2x, default: s2):
```python
@click.option('--standard', type=click.Choice(['s2', 's2x']), default='s2')
```
- Looks up config_cls and receiver_cls from registry
- Instantiates config with correct class
- Instantiates receiver with correct class

## Testing

- `tests/unit/test_base.py` — test ABC enforcement, registry operations
- `tests/unit/test_s2x_config.py` — test S2X MODCOD validation, bits per symbol
- `tests/unit/test_apsk_high.py` — test 64/128/256APSK constellation correctness
  - Contour points count per ring
  - Power normalization (avg ≈ 1.0)
  - All constellation points unique
- `tests/unit/test_s2x_receiver.py` — test receiver creation with S2X config
- `tests/unit/test_cli.py` — extend to test --standard option
- All existing tests continue passing

## Scope Boundaries

- DVB-T2, DVB-S, DVB-C — out of scope
- Transmitter/encoding — out of scope (receiver-only)
- OFDM architecture — out of scope
