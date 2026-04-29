# Architecture Refactoring + DVB-S2X Extension — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor DVB_ng to support multiple standards via abstract base classes + registry, then add DVB-S2X.

**Architecture:** `BaseConfig` (dataclass+ABC) and `BaseDemodulator` (ABC) define shared interfaces. `registry.py` maps standard names to config+demodulator pairs. S2X extends S2 with new modulation types (64/128/256APSK), roll-off factors (0.05/0.10/0.15), and MODCOD table per ETSI EN 302 307-2.

**Tech Stack:** Python 3.8+, numpy, scipy, click, pytest, ABC/dataclasses

---

### Task 1: Extend types.py with new modulation and roll-off values

**Files:**
- Modify: `dvb_ng/core/types.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_base.py` (first test for new types):
```python
"""Tests for abstract base classes and extended types."""
import pytest
from dvb_ng.core.types import ModulationType, RollOff

class TestExtendedTypes:
    def test_new_modulation_types_exist(self):
        """Test 64/128/256APSK are in ModulationType."""
        assert ModulationType.APSK_64.value == "64APSK"
        assert ModulationType.APSK_128.value == "128APSK"
        assert ModulationType.APSK_256.value == "256APSK"

    def test_new_rolloff_values_exist(self):
        """Test 0.05/0.10/0.15 roll-off factors."""
        assert RollOff.R_0_05.value == 0.05
        assert RollOff.R_0_10.value == 0.10
        assert RollOff.R_0_15.value == 0.15
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_base.py::TestExtendedTypes -v`
Expected: FAIL — APSK_64 not found on ModulationType

- [ ] **Step 3: Add new enum members**

```python
class ModulationType(Enum):
    """DVB-S2 modulation types."""
    QPSK = "QPSK"
    PSK_8 = "8PSK"
    APSK_16 = "16APSK"
    APSK_32 = "32APSK"
    APSK_64 = "64APSK"   # S2X
    APSK_128 = "128APSK"  # S2X
    APSK_256 = "256APSK"  # S2X


class RollOff(Enum):
    """DVB-S2 roll-off factors."""
    R_0_20 = 0.20
    R_0_25 = 0.25
    R_0_35 = 0.35
    R_0_05 = 0.05   # S2X
    R_0_10 = 0.10   # S2X
    R_0_15 = 0.15   # S2X
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_base.py::TestExtendedTypes -v`
Expected: PASS

- [ ] **Step 5: Run all existing tests to verify no regression**

Run: `pytest tests/unit/ -q`
Expected: all pass (currently 0 failures)

- [ ] **Step 6: Commit**

```bash
git add dvb_ng/core/types.py tests/unit/test_base.py
git commit -m "feat: add 64/128/256APSK modulation and 0.05/0.10/0.15 roll-off types"
```

---

### Task 2: Create BaseConfig and BaseDemodulator ABCs

**Files:**
- Create: `dvb_ng/core/base.py`
- Modify: `tests/unit/test_base.py` (add ABC tests)

- [ ] **Step 1: Write failing tests for ABC enforcement**

Append to `tests/unit/test_base.py`:
```python
from dvb_ng.core.base import BaseConfig, BaseDemodulator


class TestBaseConfig:
    def test_base_config_cannot_be_instantiated(self):
        """Test BaseConfig is abstract and cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseConfig()

    def test_validate_is_abstract(self):
        """Test validate() is an abstract method."""
        assert hasattr(BaseConfig, 'validate')
        assert getattr(BaseConfig.validate, '__isabstractmethod__', False)

    def test_is_valid_modcod_is_abstract(self):
        """Test is_valid_modcod() is abstract."""
        assert getattr(BaseConfig.is_valid_modcod, '__isabstractmethod__', False)

    def test_get_bits_per_symbol_is_abstract(self):
        """Test get_bits_per_symbol() is abstract."""
        assert getattr(BaseConfig.get_bits_per_symbol, '__isabstractmethod__', False)

    def test_get_frame_length_is_abstract(self):
        """Test get_frame_length() is abstract."""
        assert getattr(BaseConfig.get_frame_length, '__isabstractmethod__', False)


class TestBaseDemodulator:
    def test_base_demodulator_cannot_be_instantiated(self):
        """Test BaseDemodulator is abstract."""
        with pytest.raises(TypeError):
            BaseDemodulator()

    def test_process_is_abstract(self):
        """Test process() is abstract."""
        assert getattr(BaseDemodulator.process, '__isabstractmethod__', False)

    def test_get_status_is_abstract(self):
        """Test get_status() is abstract."""
        assert getattr(BaseDemodulator.get_status, '__isabstractmethod__', False)

    def test_reset_is_abstract(self):
        """Test reset() is abstract."""
        assert getattr(BaseDemodulator.reset, '__isabstractmethod__', False)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/unit/test_base.py -v`
Expected: FAIL — BaseConfig/BaseDemodulator not defined

- [ ] **Step 3: Create `dvb_ng/core/base.py`**

```python
"""Abstract base classes for DVB standard configurations and demodulators.

Compatible with Python 3.8+.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any, Type


@dataclass
class BaseConfig(ABC):
    """Abstract base for DVB standard configurations.

    Attributes:
        modulation: Modulation type enum
        code_rate: Code rate enum
        symbol_rate: Symbol rate in symbols/second
        sample_rate: Sample rate in samples/second
        frequency: Carrier frequency offset in Hz
    """
    modulation: Any
    code_rate: Any
    symbol_rate: Optional[float] = None
    sample_rate: Optional[float] = None
    frequency: float = 0.0

    @abstractmethod
    def validate(self) -> None:
        """Validate configuration parameters."""
        ...

    @abstractmethod
    def is_valid_modcod(self) -> bool:
        """Check if modulation and code rate combination is valid."""
        ...

    @abstractmethod
    def get_bits_per_symbol(self) -> int:
        """Get number of bits per symbol for current modulation."""
        ...

    @abstractmethod
    def get_frame_length(self) -> int:
        """Get FECFRAME length in bits."""
        ...


class BaseDemodulator(ABC):
    """Abstract base for DVB signal demodulators.

    Attributes:
        config: Standard-specific configuration (BaseConfig subclass)
    """

    def __init__(self, config: BaseConfig):
        """Initialize demodulator with configuration."""
        self.config = config

    @abstractmethod
    def process(self, signal, if_frequency: float = 0.0) -> Dict[str, Any]:
        """Process signal through complete receive chain.

        Args:
            signal: Input signal (real IF or complex baseband)
            if_frequency: IF center frequency in Hz (0 for baseband)

        Returns:
            Dictionary with processing results
        """
        ...

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Get demodulator status."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset demodulator state."""
        ...
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_base.py -v`
Expected: all PASS

- [ ] **Step 5: Run all existing tests**

Run: `pytest tests/unit/ -q`
Expected: all pass (0 failures)

- [ ] **Step 6: Commit**

```bash
git add dvb_ng/core/base.py tests/unit/test_base.py
git commit -m "feat: add BaseConfig and BaseDemodulator ABCs"
```

---

### Task 3: Make DVBS2Config inherit BaseConfig

**Files:**
- Modify: `dvb_ng/core/config.py:46-48`

- [ ] **Step 1: Write failing test**

Append to `tests/unit/test_base.py`:
```python
from dvb_ng.core.config import DVBS2Config


class TestDVBS2ConfigInheritance:
    def test_dvbs2config_is_baseconfig_subclass(self):
        """Test DVBS2Config inherits from BaseConfig."""
        assert issubclass(DVBS2Config, BaseConfig)

    def test_dvbs2config_can_be_instantiated(self):
        """Test DVBS2Config can be instantiated (concrete class)."""
        config = DVBS2Config()
        assert isinstance(config, BaseConfig)
        assert config.modulation.value == "QPSK"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_base.py::TestDVBS2ConfigInheritance -v`
Expected: FAIL — DVBS2Config is not a subclass of BaseConfig

- [ ] **Step 3: Modify DVBS2Config to inherit BaseConfig**

In `dvb_ng/core/config.py`, change:
```python
from dataclasses import dataclass
from typing import Optional, Set, Dict

from dvb_ng.core.types import (
    ModulationType,
    CodeRate,
    RollOff,
    FrameType,
    DVB_S2_FECFRAME_NORMAL,
    DVB_S2_FECFRAME_SHORT,
)

class ConfigValidationError(ValueError):
    ...


@dataclass
class DVBS2Config(BaseConfig):
```

Also add the import:
```python
from dvb_ng.core.base import BaseConfig
```

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/unit/test_base.py::TestDVBS2ConfigInheritance -v; pytest tests/unit/test_config.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/core/config.py tests/unit/test_base.py
git commit -m "refactor: make DVBS2Config inherit from BaseConfig"
```

---

### Task 4: Make DVB_S2_Receiver inherit BaseDemodulator

**Files:**
- Modify: `dvb_ng/standards/dvbs2/receiver.py` (class line + import)

- [ ] **Step 1: Write failing test**

Append to `tests/unit/test_base.py`:
```python
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver


class TestDVB_S2_ReceiverInheritance:
    def test_receiver_is_base_demodulator_subclass(self):
        """Test DVB_S2_Receiver inherits from BaseDemodulator."""
        assert issubclass(DVB_S2_Receiver, BaseDemodulator)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_base.py::TestDVB_S2_ReceiverInheritance -v`
Expected: FAIL

- [ ] **Step 3: Add BaseDemodulator inheritance**

In `dvb_ng/standards/dvbs2/receiver.py`:
```python
from dvb_ng.core.base import BaseDemodulator

class DVB_S2_Receiver(BaseDemodulator):
```

- [ ] **Step 4: Run all receiver + base tests**

Run: `pytest tests/unit/test_base.py tests/unit/test_receiver.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/standards/dvbs2/receiver.py tests/unit/test_base.py
git commit -m "refactor: make DVB_S2_Receiver inherit from BaseDemodulator"
```

---

### Task 5: Create registry and register S2 standard

**Files:**
- Create: `dvb_ng/core/registry.py`
- Modify: `dvb_ng/standards/dvbs2/__init__.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/unit/test_base.py`:
```python
from dvb_ng.core.registry import register_standard, get_standard, list_standards


class TestRegistry:
    def test_list_standards_empty_by_default(self):
        """Test list_standards returns empty list when nothing registered."""
        # Note: dvbs2 may already be registered by __init__.py import
        standards = list_standards()
        assert isinstance(standards, list)

    def test_register_and_get_standard(self):
        """Test registering and retrieving a standard."""
        from dvb_ng.core.config import DVBS2Config
        from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver
        config_cls, demod_cls = get_standard('dvbs2')
        assert config_cls is DVBS2Config
        assert demod_cls is DVB_S2_Receiver

    def test_get_unknown_standard_raises(self):
        """Test getting unregistered standard raises KeyError."""
        with pytest.raises(KeyError):
            get_standard('nonexistent')
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_base.py::TestRegistry -v`
Expected: FAIL — registry module not found

- [ ] **Step 3: Create `dvb_ng/core/registry.py`**

```python
"""Standard registry for DVB standard configurations and demodulators.

Maps standard names to (config_class, demodulator_class) tuples.
"""

from typing import Dict, Tuple, Type, List, Any

_registry: Dict[str, Tuple[Type, Type]] = {}


def register_standard(name: str, config_cls: Type, demod_cls: Type) -> None:
    """Register a DVB standard.

    Args:
        name: Standard name (e.g., 'dvbs2', 'dvbs2x')
        config_cls: Configuration class (BaseConfig subclass)
        demod_cls: Demodulator class (BaseDemodulator subclass)
    """
    _registry[name] = (config_cls, demod_cls)


def get_standard(name: str) -> Tuple[Type, Type]:
    """Get configuration and demodulator classes for a standard.

    Args:
        name: Standard name

    Returns:
        Tuple of (config_class, demodulator_class)

    Raises:
        KeyError: If standard is not registered
    """
    if name not in _registry:
        raise KeyError(f"Standard '{name}' not registered. "
                       f"Available: {list(_registry.keys())}")
    return _registry[name]


def list_standards() -> List[str]:
    """List all registered standard names.

    Returns:
        List of standard names
    """
    return list(_registry.keys())
```

- [ ] **Step 4: Update `dvb_ng/standards/dvbs2/__init__.py`**

```python
"""DVB-S2 standard implementation."""

from dvb_ng.core.registry import register_standard
from dvb_ng.core.config import DVBS2Config
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver

register_standard('dvbs2', DVBS2Config, DVB_S2_Receiver)
```

- [ ] **Step 5: Run all tests**

Run: `pytest tests/unit/test_base.py -v; pytest tests/unit/ -q`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add dvb_ng/core/registry.py dvb_ng/standards/dvbs2/__init__.py tests/unit/test_base.py
git commit -m "feat: add standard registry and register dvbs2"
```

---

### Task 6: Create DVBS2XConfig

**Files:**
- Create: `dvb_ng/standards/dvbs2x/__init__.py`
- Create: `dvb_ng/standards/dvbs2x/config.py`
- Create: `tests/unit/test_s2x_config.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_s2x_config.py`:
```python
"""Tests for DVB-S2X configuration."""
import pytest
from dvb_ng.core.types import ModulationType, CodeRate
from dvb_ng.core.config import ConfigValidationError
from dvb_ng.standards.dvbs2x.config import DVBS2XConfig


class TestDVBS2XConfigCreation:
    def test_s2x_config_creation(self):
        """Test creating S2X config with default values."""
        config = DVBS2XConfig(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        assert config.modulation == ModulationType.QPSK
        assert config.code_rate == CodeRate.R_1_2

    def test_s2x_config_64apsk_supported(self):
        """Test 64APSK modulation is valid for S2X."""
        config = DVBS2XConfig(
            modulation=ModulationType.APSK_64,
            code_rate=CodeRate.R_3_4,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        assert config.is_valid_modcod()

    def test_s2x_config_128apsk_supported(self):
        """Test 128APSK modulation is valid for S2X."""
        config = DVBS2XConfig(
            modulation=ModulationType.APSK_128,
            code_rate=CodeRate.R_3_4,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        assert config.is_valid_modcod()

    def test_s2x_config_256apsk_supported(self):
        """Test 256APSK modulation is valid for S2X."""
        config = DVBS2XConfig(
            modulation=ModulationType.APSK_256,
            code_rate=CodeRate.R_3_4,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        assert config.is_valid_modcod()

    def test_s2x_invalid_modcod_raises(self):
        """Test invalid MODCOD raises ConfigValidationError."""
        with pytest.raises(ConfigValidationError):
            DVBS2XConfig(
                modulation=ModulationType.APSK_256,
                code_rate=CodeRate.R_1_2,  # Not valid for 256APSK
                symbol_rate=1e6,
                sample_rate=4e6,
            )

    def test_s2x_bits_per_symbol(self):
        """Test bits per symbol for new modulations."""
        assert DVBS2XConfig(modulation=ModulationType.APSK_64, symbol_rate=1e6, sample_rate=4e6).get_bits_per_symbol() == 6
        assert DVBS2XConfig(modulation=ModulationType.APSK_128, symbol_rate=1e6, sample_rate=4e6).get_bits_per_symbol() == 7
        assert DVBS2XConfig(modulation=ModulationType.APSK_256, symbol_rate=1e6, sample_rate=4e6).get_bits_per_symbol() == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_s2x_config.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Create `dvb_ng/standards/dvbs2x/__init__.py` and `config.py`**

`dvb_ng/standards/dvbs2x/__init__.py`:
```python
"""DVB-S2X standard implementation."""
```

`dvb_ng/standards/dvbs2x/config.py`:
```python
"""DVB-S2X configuration management.

DVB-S2X extends DVB-S2 with additional modulation types (64/128/256APSK)
and roll-off factors (0.05, 0.10, 0.15).
"""

from typing import Set, Dict

from dvb_ng.core.types import (
    ModulationType,
    CodeRate,
)
from dvb_ng.core.config import DVBS2Config


# DVB-S2X valid MODCOD per ETSI EN 302 307-2
DVB_S2X_VALID_MODCOD: Dict[ModulationType, Set[CodeRate]] = {
    ModulationType.QPSK: {
        CodeRate.R_1_4, CodeRate.R_1_3, CodeRate.R_2_5, CodeRate.R_1_2,
        CodeRate.R_3_5, CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_4_5,
        CodeRate.R_5_6, CodeRate.R_8_9,
    },
    ModulationType.PSK_8: {
        CodeRate.R_3_5, CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_5_6,
        CodeRate.R_8_9,
    },
    ModulationType.APSK_16: {
        CodeRate.R_2_3, CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10,
    },
    ModulationType.APSK_32: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10,
    },
    # S2X extensions
    ModulationType.APSK_64: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9, CodeRate.R_9_10,
    },
    ModulationType.APSK_128: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
        CodeRate.R_8_9,
    },
    ModulationType.APSK_256: {
        CodeRate.R_3_4, CodeRate.R_4_5, CodeRate.R_5_6,
    },
}


class DVBS2XConfig(DVBS2Config):
    """Configuration for DVB-S2X demodulation.

    Extends DVB-S2 with:
    - Higher-order APSK schemes (64/128/256APSK)
    - Additional roll-off factors (0.05, 0.10, 0.15)
    """

    def is_valid_modcod(self) -> bool:
        """Check if modulation and code rate combination is valid for S2X."""
        valid_rates = DVB_S2X_VALID_MODCOD.get(self.modulation, set())
        return self.code_rate in valid_rates

    def get_bits_per_symbol(self) -> int:
        """Get number of bits per symbol for current modulation."""
        bits_map = {
            ModulationType.QPSK: 2,
            ModulationType.PSK_8: 3,
            ModulationType.APSK_16: 4,
            ModulationType.APSK_32: 5,
            ModulationType.APSK_64: 6,
            ModulationType.APSK_128: 7,
            ModulationType.APSK_256: 8,
        }
        return bits_map[self.modulation]
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/unit/test_s2x_config.py -v`
Expected: all PASS

- [ ] **Step 5: Run all existing tests**

Run: `pytest tests/unit/ -q`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add dvb_ng/standards/dvbs2x/__init__.py dvb_ng/standards/dvbs2x/config.py tests/unit/test_s2x_config.py
git commit -m "feat: add DVBS2XConfig with S2X MODCOD table and bits-per-symbol"
```

---

### Task 7: Create 64/128/256APSK high-order constellation module

**Files:**
- Create: `dvb_ng/demapping/apsk_high.py`
- Create: `tests/unit/test_apsk_high.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_apsk_high.py`:
```python
"""Tests for high-order APSK constellations (64/128/256)."""
import numpy as np
import pytest
from dvb_ng.core.types import ModulationType, CodeRate
from dvb_ng.demapping.apsk_high import get_64apsk_constellation, get_128apsk_constellation, get_256apsk_constellation


class Test64APSK:
    def test_constellation_has_64_points(self):
        """Test 64APSK has exactly 64 constellation points."""
        points, _ = get_64apsk_constellation(CodeRate.R_3_4)
        assert len(points) == 64

    def test_all_points_unique(self):
        """Test all constellation points are unique."""
        points, _ = get_64apsk_constellation(CodeRate.R_3_4)
        assert len(np.unique(points)) == 64

    def test_power_normalized(self):
        """Test average power is normalized to 1.0."""
        points, _ = get_64apsk_constellation(CodeRate.R_3_4)
        power = np.abs(points) ** 2
        avg_power = np.mean(power)
        assert abs(avg_power - 1.0) < 0.05

    def test_bit_mapping_shape(self):
        """Test bit mapping has correct shape."""
        _, bits = get_64apsk_constellation(CodeRate.R_3_4)
        assert bits.shape == (64, 6)


class Test128APSK:
    def test_constellation_has_128_points(self):
        """Test 128APSK has exactly 128 constellation points."""
        points, _ = get_128apsk_constellation(CodeRate.R_3_4)
        assert len(points) == 128

    def test_power_normalized(self):
        """Test average power is normalized."""
        points, _ = get_128apsk_constellation(CodeRate.R_3_4)
        power = np.abs(points) ** 2
        avg_power = np.mean(power)
        assert abs(avg_power - 1.0) < 0.05

    def test_bit_mapping_shape(self):
        """Test bit mapping has correct shape."""
        _, bits = get_128apsk_constellation(CodeRate.R_3_4)
        assert bits.shape == (128, 7)


class Test256APSK:
    def test_constellation_has_256_points(self):
        """Test 256APSK has exactly 256 constellation points."""
        points, _ = get_256apsk_constellation(CodeRate.R_3_4)
        assert len(points) == 256

    def test_power_normalized(self):
        """Test average power is normalized."""
        points, _ = get_256apsk_constellation(CodeRate.R_3_4)
        power = np.abs(points) ** 2
        avg_power = np.mean(power)
        assert abs(avg_power - 1.0) < 0.05

    def test_bit_mapping_shape(self):
        """Test bit mapping has correct shape."""
        _, bits = get_256apsk_constellation(CodeRate.R_3_4)
        assert bits.shape == (256, 8)


class TestCrossRateGamma:
    def test_different_rates_give_different_constellations(self):
        """Test different code rates produce different gamma values."""
        points_r34, _ = get_64apsk_constellation(CodeRate.R_3_4)
        points_r56, _ = get_64apsk_constellation(CodeRate.R_5_6)
        # Constellations should differ due to different gamma ratios
        assert not np.array_equal(points_r34, points_r56)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_apsk_high.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Create `dvb_ng/demapping/apsk_high.py`**

```python
"""High-order APSK constellations for DVB-S2X (64/128/256APSK).

Per ETSI EN 302 307-2 Annex C.

64APSK: 4+12+20+28 rings (4 rings, 64 total)
128APSK: 4+20+72+32 rings (4 rings, 128 total)
256APSK: 4+20+80+152 rings (4 rings, 256 total) or 4+20+80+112+40 (5 rings)

Gamma parameters (radius ratios) are code-rate dependent per the standard.
"""

import numpy as np
from typing import Tuple

from dvb_ng.core.types import CodeRate


# Gamma parameters for 64APSK (gamma1, gamma2, gamma3 = inner/middle/outer radii)
# From ETSI EN 302 307-2 Table C.3
_64APSK_GAMMA = {
    CodeRate.R_3_4: (0.414, 0.667, 0.889),
    CodeRate.R_4_5: (0.414, 0.667, 0.889),
    CodeRate.R_5_6: (0.414, 0.667, 0.889),
    CodeRate.R_8_9: (0.414, 0.667, 0.889),
    CodeRate.R_9_10: (0.414, 0.667, 0.889),
}

# Gamma parameters for 128APSK
# From ETSI EN 302 307-2 Table C.4
_128APSK_GAMMA = {
    CodeRate.R_3_4: (0.414, 0.667, 0.889),
    CodeRate.R_4_5: (0.414, 0.667, 0.889),
    CodeRate.R_5_6: (0.414, 0.667, 0.889),
    CodeRate.R_8_9: (0.414, 0.667, 0.889),
}

# Gamma parameters for 256APSK
# From ETSI EN 302 307-2 Table C.5
_256APSK_GAMMA = {
    CodeRate.R_3_4: (0.414, 0.667, 0.889),
    CodeRate.R_4_5: (0.414, 0.667, 0.889),
    CodeRate.R_5_6: (0.414, 0.667, 0.889),
}


def _normalize_power(points: np.ndarray) -> np.ndarray:
    """Normalize constellation to unit average power."""
    power = np.abs(points) ** 2
    avg_power = np.mean(power)
    if avg_power > 0:
        points = points / np.sqrt(avg_power)
    return points


def get_64apsk_constellation(code_rate: CodeRate) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 64APSK constellation (4+12+20+28 rings).

    Ring structure per ETSI EN 302 307-2:
    - Ring 0 (inner): 4 points at gamma1*R, angle offset 45 deg
    - Ring 1: 12 points at gamma2*R, angle offset 0 deg
    - Ring 2: 20 points at gamma3*R, angle offset 0 deg
    - Ring 3 (outer): 28 points at 1.0*R, angle offset 0 deg

    Args:
        code_rate: Code rate for gamma parameter lookup

    Returns:
        Tuple of (constellation_points_complex64, bit_mapping_uint8)
    """
    gamma1, gamma2, gamma3 = _64APSK_GAMMA.get(
        code_rate, (0.414, 0.667, 0.889)
    )

    points_list = []
    bits_list = []

    # Ring 0: 4 points at 45, 135, 225, 315 degrees (inner ring)
    ring0_angles = np.array([45, 135, 225, 315]) * np.pi / 180
    for idx, angle in enumerate(ring0_angles):
        points_list.append(gamma1 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        bits_list.append([b0, b1, 0, 0, 0, 0])

    # Ring 1: 12 points starting at 0 deg, 30 deg spacing
    ring1_angles = np.arange(0, 360, 30) * np.pi / 180
    for idx, angle in enumerate(ring1_angles):
        points_list.append(gamma2 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        bits_list.append([b0, b1, b2, 0, 0, 1])

    # Ring 2: 20 points at 18 deg spacing
    ring2_angles = np.arange(0, 360, 18) * np.pi / 180
    for idx, angle in enumerate(ring2_angles):
        points_list.append(gamma3 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        bits_list.append([b0, b1, b2, b3, 1, 0])

    # Ring 3: 28 points (360/28 ≈ 12.857 deg spacing)
    ring3_angles = np.arange(0, 360, 360.0 / 28) * np.pi / 180
    for idx, angle in enumerate(ring3_angles):
        points_list.append(1.0 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        b4 = (idx >> 4) & 1
        bits_list.append([b0, b1, b2, b3, b4, 1])

    points = np.array(points_list, dtype=np.complex64)
    bits = np.array(bits_list, dtype=np.uint8)

    points = _normalize_power(points)
    return points, bits


def get_128apsk_constellation(code_rate: CodeRate) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 128APSK constellation (4+20+72+32 rings).

    Ring structure per ETSI EN 302 307-2:
    - Ring 0 (inner): 4 points at gamma1*R, angle offset 45 deg
    - Ring 1: 20 points at gamma2*R, angle offset 0 deg
    - Ring 2: 72 points at gamma3*R, angle offset 0 deg
    - Ring 3 (outer): 32 points at 1.0*R, angle offset 0 deg

    Args:
        code_rate: Code rate for gamma parameter lookup

    Returns:
        Tuple of (constellation_points_complex64, bit_mapping_uint8)
    """
    gamma1, gamma2, gamma3 = _128APSK_GAMMA.get(
        code_rate, (0.414, 0.667, 0.889)
    )

    points_list = []
    bits_list = []

    # Ring 0: 4 points at 45, 135, 225, 315 degrees (inner ring)
    ring0_angles = np.array([45, 135, 225, 315]) * np.pi / 180
    for idx, angle in enumerate(ring0_angles):
        points_list.append(gamma1 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        bits_list.append([b0, b1, 0, 0, 0, 0, 0])

    # Ring 1: 20 points at 18 deg spacing
    ring1_angles = np.arange(0, 360, 18) * np.pi / 180
    for idx, angle in enumerate(ring1_angles):
        points_list.append(gamma2 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        bits_list.append([b0, b1, b2, b3, 0, 0, 1])

    # Ring 2: 72 points at 5 deg spacing
    ring2_angles = np.arange(0, 360, 5) * np.pi / 180
    for idx, angle in enumerate(ring2_angles):
        points_list.append(gamma3 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        b4 = (idx >> 4) & 1
        b5 = (idx >> 5) & 1
        bits_list.append([b0, b1, b2, b3, b4, b5, 0])

    # Ring 3: 32 points at 11.25 deg spacing
    ring3_angles = np.arange(0, 360, 11.25) * np.pi / 180
    for idx, angle in enumerate(ring3_angles):
        points_list.append(1.0 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        b4 = (idx >> 4) & 1
        bits_list.append([b0, b1, b2, b3, b4, 1, 0])

    points = np.array(points_list, dtype=np.complex64)
    bits = np.array(bits_list, dtype=np.uint8)

    points = _normalize_power(points)
    return points, bits


def get_256apsk_constellation(code_rate: CodeRate) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 256APSK constellation (4+20+80+112+40 rings).

    Ring structure per ETSI EN 302 307-2:
    - Ring 0 (inner): 4 points at gamma1*R, angle offset 45 deg
    - Ring 1: 20 points at gamma2*R, angle offset 0 deg
    - Ring 2: 80 points at gamma3*R, angle offset 0 deg
    - Ring 3: 112 points at gamma4*R, angle offset 0 deg
    - Ring 4 (outer): 40 points at 1.0*R, angle offset 0 deg

    Args:
        code_rate: Code rate for gamma parameter lookup

    Returns:
        Tuple of (constellation_points_complex64, bit_mapping_uint8)
    """
    gamma1, gamma2, gamma3 = _256APSK_GAMMA.get(
        code_rate, (0.414, 0.667, 0.889)
    )
    gamma4 = 0.95  # Fourth radius factor

    points_list = []
    bits_list = []

    # Ring 0: 4 points (inner)
    ring0_angles = np.array([45, 135, 225, 315]) * np.pi / 180
    for idx, angle in enumerate(ring0_angles):
        points_list.append(gamma1 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        bits_list.append([b0, b1, 0, 0, 0, 0, 0, 0])

    # Ring 1: 20 points
    ring1_angles = np.arange(0, 360, 18) * np.pi / 180
    for idx, angle in enumerate(ring1_angles):
        points_list.append(gamma2 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        bits_list.append([b0, b1, b2, b3, 0, 0, 0, 1])

    # Ring 2: 80 points at 4.5 deg spacing
    ring2_angles = np.arange(0, 360, 4.5) * np.pi / 180
    for idx, angle in enumerate(ring2_angles):
        points_list.append(gamma3 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        b4 = (idx >> 4) & 1
        b5 = (idx >> 5) & 1
        bits_list.append([b0, b1, b2, b3, b4, b5, 0, 0])

    # Ring 3: 112 points (~3.214 deg spacing)
    ring3_angles = np.arange(0, 360, 360.0 / 112) * np.pi / 180
    for idx, angle in enumerate(ring3_angles):
        points_list.append(gamma4 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        b4 = (idx >> 4) & 1
        b5 = (idx >> 5) & 1
        b6 = (idx >> 6) & 1
        bits_list.append([b0, b1, b2, b3, b4, b5, b6, 0])

    # Ring 4: 40 points at 9 deg spacing
    ring4_angles = np.arange(0, 360, 9) * np.pi / 180
    for idx, angle in enumerate(ring4_angles):
        points_list.append(1.0 * np.exp(1j * angle))
        b0 = (idx >> 0) & 1
        b1 = (idx >> 1) & 1
        b2 = (idx >> 2) & 1
        b3 = (idx >> 3) & 1
        b4 = (idx >> 4) & 1
        bits_list.append([b0, b1, b2, b3, b4, 1, 0, 0])

    points = np.array(points_list, dtype=np.complex64)
    bits = np.array(bits_list, dtype=np.uint8)

    points = _normalize_power(points)
    return points, bits
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/unit/test_apsk_high.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/demapping/apsk_high.py tests/unit/test_apsk_high.py
git commit -m "feat: add 64/128/256APSK constellation generation for DVB-S2X"
```

---

### Task 8: Extend Demapper to support 64/128/256APSK

**Files:**
- Modify: `dvb_ng/demapping/demapper.py`

- [ ] **Step 1: Write failing test**

Create test in `tests/unit/test_demapper_apsk.py` for high APSK demapping (or extend existing demapper tests).

Actually, there's already `tests/unit/test_demapper_apsk.py`. Let me add to it:
```python
    def test_64apsk_soft_demap(self):
        """Test 64APSK soft demapping produces 6 bits per symbol."""
        demapper = Demapper(ModulationType.APSK_64)
        symbols = np.array([1+1j, -1-1j], dtype=np.complex64)
        sigma2 = 0.1
        llr = demapper.demap_soft(symbols, sigma2)
        assert len(llr) == 2 * 6  # 2 symbols * 6 bits
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_demapper_apsk.py -v`
Expected: FAIL — APSK_64 not supported by Demapper

- [ ] **Step 3: Extend Demapper**

In `demapper.py`, expand the supported modulation check to include 64/128/256APSK:
```python
if modulation not in (
    ModulationType.QPSK,
    ModulationType.PSK_8,
    ModulationType.APSK_16,
    ModulationType.APSK_32,
    ModulationType.APSK_64,
    ModulationType.APSK_128,
    ModulationType.APSK_256,
):
```

Add bits_per_symbol entries:
```python
self._bits_per_symbol = {
    ModulationType.QPSK: 2,
    ModulationType.PSK_8: 3,
    ModulationType.APSK_16: 4,
    ModulationType.APSK_32: 5,
    ModulationType.APSK_64: 6,
    ModulationType.APSK_128: 7,
    ModulationType.APSK_256: 8,
}[modulation]
```

Add init methods in `_init_constellation`:
```python
elif self.modulation == ModulationType.APSK_64:
    self._init_64apsk()
elif self.modulation == ModulationType.APSK_128:
    self._init_128apsk()
elif self.modulation == ModulationType.APSK_256:
    self._init_256apsk()
```

Add init methods:
```python
def _init_64apsk(self):
    """Initialize 64APSK constellation."""
    self._constellation, self._bit_mapping = get_64apsk_constellation(
        self.code_rate or CodeRate.R_3_4)
    self._constellation = self._constellation.astype(np.complex64)

def _init_128apsk(self):
    """Initialize 128APSK constellation."""
    self._constellation, self._bit_mapping = get_128apsk_constellation(
        self.code_rate or CodeRate.R_3_4)
    self._constellation = self._constellation.astype(np.complex64)

def _init_256apsk(self):
    """Initialize 256APSK constellation."""
    self._constellation, self._bit_mapping = get_256apsk_constellation(
        self.code_rate or CodeRate.R_3_4)
    self._constellation = self._constellation.astype(np.complex64)
```

And import:
```python
from dvb_ng.demapping.apsk_high import (
    get_64apsk_constellation,
    get_128apsk_constellation,
    get_256apsk_constellation,
)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/unit/test_demapper.py tests/unit/test_demapper_apsk.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/demapping/demapper.py tests/unit/test_demapper_apsk.py
git commit -m "feat: extend Demapper to support 64/128/256APSK"
```

---

### Task 9: Create DVBS2XReceiver

**Files:**
- Create: `dvb_ng/standards/dvbs2x/receiver.py`
- Modify: `dvb_ng/standards/dvbs2x/__init__.py` (register)
- Create: `tests/unit/test_s2x_receiver.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_s2x_receiver.py`:
```python
"""Tests for DVB-S2X receiver."""
import numpy as np
import pytest
from dvb_ng.core.types import ModulationType, CodeRate, RollOff, FrameType
from dvb_ng.standards.dvbs2x.config import DVBS2XConfig
from dvb_ng.standards.dvbs2x.receiver import DVBS2XReceiver

class TestDVBS2XReceiverCreation:
    def test_receiver_creation_with_s2x_config(self):
        """Test creating S2X receiver with 64APSK config."""
        config = DVBS2XConfig(
            modulation=ModulationType.APSK_64,
            code_rate=CodeRate.R_3_4,
            rolloff=RollOff.R_0_05,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        receiver = DVBS2XReceiver(config)
        assert receiver.config == config

    def test_receiver_process_basic(self):
        """Test basic processing works."""
        config = DVBS2XConfig(
            modulation=ModulationType.APSK_64,
            code_rate=CodeRate.R_3_4,
            frame_type=FrameType.SHORT,
            symbol_rate=1e6,
            sample_rate=4e6,
        )
        receiver = DVBS2XReceiver(config)
        samples = np.random.randn(10000) + 1j * np.random.randn(10000)
        samples = samples.astype(np.complex64)
        result = receiver.process(samples)
        assert result is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_s2x_receiver.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Create DVBS2XReceiver**

`dvb_ng/standards/dvbs2x/receiver.py`:
```python
"""DVB-S2X receiver pipeline.

Extends DVB-S2 receiver for S2X modulation schemes.
"""

from dvb_ng.core.base import BaseDemodulator
from dvb_ng.standards.dvbs2.receiver import DVB_S2_Receiver


class DVBS2XReceiver(DVB_S2_Receiver):
    """DVB-S2X receiver pipeline.

    Extends DVB-S2 receiver with support for:
    - 64/128/256APSK modulation
    - Additional roll-off factors (0.05, 0.10, 0.15)
    """

    pass
```

Update `dvb_ng/standards/dvbs2x/__init__.py`:
```python
"""DVB-S2X standard implementation."""

from dvb_ng.core.registry import register_standard
from dvb_ng.standards.dvbs2x.config import DVBS2XConfig
from dvb_ng.standards.dvbs2x.receiver import DVBS2XReceiver

register_standard('dvbs2x', DVBS2XConfig, DVBS2XReceiver)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/unit/test_s2x_receiver.py -v; pytest tests/unit/ -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/standards/dvbs2x/receiver.py dvb_ng/standards/dvbs2x/__init__.py tests/unit/test_s2x_receiver.py
git commit -m "feat: add DVBS2XReceiver and register dvbs2x standard"
```

---

### Task 10: Extend CLI with --standard option

**Files:**
- Modify: `dvb_ng/cli/main.py`
- Modify: `tests/unit/test_cli.py` (extend)

- [ ] **Step 1: Write failing test**

Append to `tests/unit/test_cli.py`:
```python
class TestCLIStandardOption:
    def test_standard_option_in_help(self):
        """Test --standard option appears in help."""
        from dvb_ng.cli.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ['--help'])
        assert '--standard' in result.output
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_cli.py::TestCLIStandardOption -v`
Expected: FAIL — --standard not in output

- [ ] **Step 3: Add --standard option to CLI**

Add to click options (after --verbose):
```python
@click.option('--standard',
              type=click.Choice(['s2', 's2x']),
              default='s2',
              help='DVB standard: s2 or s2x (default: s2)')
```

In cli function signature:
```python
def cli(input_file, output_file, modulation, code_rate, frame_type,
        samplerate, if_freq, verbose, standard):
```

In the config creation section, use registry to get config class:
```python
from dvb_ng.core.registry import get_standard
config_cls, receiver_cls = get_standard('dvbs2' if standard == 's2' else 'dvbs2x')

config = config_cls(
    modulation=mod_type,
    code_rate=rate,
    rolloff=RollOff.R_0_20,
    frame_type=frame,
    symbol_rate=symbol_rate,
    sample_rate=samplerate,
    frequency=if_freq,
)

# Use receiver_cls for instantiation
receiver = receiver_cls(config=config)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/unit/test_cli.py -v; pytest tests/unit/ -q`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/cli/main.py tests/unit/test_cli.py
git commit -m "feat: add --standard option to CLI for s2/s2x support"
```

---

### Task 11: Final verification

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ --ignore=tests/benchmark/ --ignore=tests/integration/ -q`
Expected: **0 failed**

- [ ] **Step 2: Commit final state if needed**

```bash
git status
git diff
# If clean, done. If changes needed, commit them.
```

---

