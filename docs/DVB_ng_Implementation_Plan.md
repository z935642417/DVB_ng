# DVB-ng Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python-based DVB-S2 demodulation and decoding library that processes 16-bit IF real signals or 16-bit IQ data to output MPEG transport streams.

**Architecture:** Pipeline-based architecture with clear stage boundaries. Each processing stage is independently testable. DVB-S2 is implemented first as the primary standard, with infrastructure designed for future extension to DVB-S, S2X, T, T2.

**Tech Stack:** Python 3.8+, NumPy (numerical computing), SciPy (signal processing), pytest (testing), Click (CLI)

---

## 0. Project Initialization

### Task 0.1: Project Structure Setup

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `dvb_ng/__init__.py`
- Create: `tests/__init__.py`
- Create: `.gitignore`

**Dependencies to add:**
- numpy >= 1.20.0
- scipy >= 1.7.0
- pytest >= 7.0.0
- click >= 8.0.0

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=45", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "dvb-ng"
version = "0.1.0"
description = "DVB signal demodulation and decoding library"
readme = "README.md"
requires-python = ">=3.8"
license = {text = "MIT"}
authors = [
    {name = "Your Name", email = "your.email@example.com"}
]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
]
dependencies = [
    "numpy>=1.20.0",
    "scipy>=1.7.0",
    "click>=8.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
    "pytest-cov>=3.0.0",
    "black>=22.0.0",
    "flake8>=4.0.0",
]

[project.scripts]
dvb-ng = "dvb_ng.cli:main"

[tool.setuptools.packages.find]
where = ["."]
include = ["dvb_ng*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = "test_*.py"
python_classes = "Test*"
python_functions = "test_*"

[tool.black]
line-length = 88
target-version = ['py38']
```

- [ ] **Step 2: Create directory structure**

```bash
mkdir -p dvb_ng/{core,io,dsp,fec,demapping,framing,standards/dvbs2,cli}
mkdir -p tests/{unit,integration}
mkdir -p examples
mkdir -p docs
```

- [ ] **Step 3: Create .gitignore**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
ENV/
env/
.venv

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# Testing
.pytest_cache/
.coverage
htmlcov/

# Data files (don't commit large IQ files)
*.iq
*.bin
*.dat
*.ts

# OS
.DS_Store
Thumbs.db
```

- [ ] **Step 4: Create dvb_ng/__init__.py**

```python
"""DVB-ng: A Python library for DVB signal demodulation and decoding."""

__version__ = "0.1.0"
__author__ = "Your Name"

from dvb_ng.core.types import IQSample, Symbol, BitLLR
from dvb_ng.standards.dvbs2.demodulator import DVBS2Demodulator

__all__ = [
    "IQSample",
    "Symbol", 
    "BitLLR",
    "DVBS2Demodulator",
]
```

- [ ] **Step 5: Create tests/__init__.py**

```python
"""Test suite for dvb-ng."""
```

- [ ] **Step 6: Install in development mode**

```bash
pip install -e ".[dev]"
```

Expected: Package installs without errors, pytest command available.

- [ ] **Step 7: Initial commit**

```bash
git add .
git commit -m "chore: initial project structure"
```

---

## 1. Core Infrastructure Module

### Task 1.1: Type Definitions (Python 3.8 Compatible)

**Files:**
- Create: `dvb_ng/core/types.py`
- Test: `tests/unit/test_types.py`

- [ ] **Step 1: Write type definition tests**

```python
# tests/unit/test_types.py
import numpy as np
import pytest
from typing import List

from dvb_ng.core.types import (
    IQSample,
    Symbol,
    BitLLR,
    ModulationType,
    CodeRate,
    RollOff,
)


def test_iq_sample_creation():
    """Test IQSample type alias works with numpy arrays."""
    samples = np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64)
    # IQSample is just a type alias, so this should work
    iq_data: IQSample = samples
    assert iq_data.dtype == np.complex64
    assert len(iq_data) == 2


def test_symbol_creation():
    """Test Symbol type alias."""
    symbols = np.array([0.5 + 0.5j, -0.5 - 0.5j], dtype=np.complex64)
    sym_data: Symbol = symbols
    assert sym_data.dtype == np.complex64


def test_bit_llr_creation():
    """Test BitLLR type alias."""
    llrs = np.array([1.5, -2.3, 0.8], dtype=np.float32)
    llr_data: BitLLR = llrs
    assert llr_data.dtype == np.float32


def test_modulation_type_enum():
    """Test ModulationType enum values."""
    assert ModulationType.QPSK.value == "QPSK"
    assert ModulationType.PSK_8.value == "8PSK"
    assert ModulationType.APSK_16.value == "16APSK"
    assert ModulationType.APSK_32.value == "32APSK"


def test_code_rate_enum():
    """Test CodeRate enum values."""
    assert CodeRate.R_1_4.numerator == 1
    assert CodeRate.R_1_4.denominator == 4
    assert CodeRate.R_9_10.rate == 0.9


def test_rolloff_enum():
    """Test RollOff enum values."""
    assert RollOff.R_0_20.value == 0.20
    assert RollOff.R_0_25.value == 0.25
    assert RollOff.R_0_35.value == 0.35
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/unit/test_types.py -v
```

Expected: ImportError - cannot import name 'IQSample'

- [ ] **Step 3: Implement type definitions**

```python
# dvb_ng/core/types.py
"""Type definitions for dvb-ng.

Compatible with Python 3.8+ (uses typing module, not | operator).
"""

from typing import Union, List, NewType
from enum import Enum
import numpy as np


# Type aliases for signal data
IQSample = NewType("IQSample", np.ndarray)  # Complex64 array
Symbol = NewType("Symbol", np.ndarray)  # Complex64 array after demod
BitLLR = NewType("BitLLR", np.ndarray)  # Float32 array of LLR values


class ModulationType(Enum):
    """DVB-S2 modulation types."""
    QPSK = "QPSK"
    PSK_8 = "8PSK"
    APSK_16 = "16APSK"
    APSK_32 = "32APSK"


class CodeRate(Enum):
    """DVB-S2 code rates."""
    R_1_4 = (1, 4)
    R_1_3 = (1, 3)
    R_2_5 = (2, 5)
    R_1_2 = (1, 2)
    R_3_5 = (3, 5)
    R_2_3 = (2, 3)
    R_3_4 = (3, 4)
    R_4_5 = (4, 5)
    R_5_6 = (5, 6)
    R_8_9 = (8, 9)
    R_9_10 = (9, 10)
    
    def __init__(self, numerator: int, denominator: int):
        self.numerator = numerator
        self.denominator = denominator
        self.rate = numerator / denominator


class RollOff(Enum):
    """DVB-S2 roll-off factors."""
    R_0_20 = 0.20
    R_0_25 = 0.25
    R_0_35 = 0.35


class FrameType(Enum):
    """DVB-S2 frame types."""
    SHORT = "short"  # 16200 bits
    NORMAL = "normal"  # 64800 bits


# Constants
DVB_S2_FECFRAME_SHORT = 16200
DVB_S2_FECFRAME_NORMAL = 64800
DVB_S2_PLHEADER_LENGTH = 90  # symbols
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/unit/test_types.py -v
```

Expected: All 7 tests pass

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/core/types.py tests/unit/test_types.py
git commit -m "feat(core): add type definitions for signals and enums"
```

---

### Task 1.2: Configuration Management

**Files:**
- Create: `dvb_ng/core/config.py`
- Test: `tests/unit/test_config.py`

- [ ] **Step 1: Write configuration tests**

```python
# tests/unit/test_config.py
import pytest
from dataclasses import dataclass
from typing import Optional

from dvb_ng.core.config import DVBS2Config, ConfigValidationError
from dvb_ng.core.types import ModulationType, CodeRate, RollOff, FrameType


def test_dvbs2_config_creation():
    """Test basic DVB-S2 config creation."""
    config = DVBS2Config(
        modulation=ModulationType.QPSK,
        code_rate=CodeRate.R_1_2,
        rolloff=RollOff.R_0_20,
        frame_type=FrameType.NORMAL,
        symbol_rate=10e6,
        sample_rate=40e6,
    )
    assert config.modulation == ModulationType.QPSK
    assert config.code_rate == CodeRate.R_1_2


def test_dvbs2_config_validation_invalid_modcod():
    """Test validation rejects invalid MODCOD combinations."""
    # QPSK 9/10 is invalid in DVB-S2
    with pytest.raises(ConfigValidationError):
        DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_9_10,
            rolloff=RollOff.R_0_20,
        )


def test_dvbs2_config_validation_valid_modcod():
    """Test validation accepts valid MODCOD combinations."""
    # Should not raise
    config = DVBS2Config(
        modulation=ModulationType.QPSK,
        code_rate=CodeRate.R_1_2,
        rolloff=RollOff.R_0_20,
    )
    assert config.is_valid_modcod()


def test_dvbs2_config_symbol_rate_validation():
    """Test symbol rate must be positive."""
    with pytest.raises(ConfigValidationError):
        DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=-10e6,
        )


def test_dvbs2_config_sample_rate_ratio():
    """Test sample rate must be >= 2x symbol rate."""
    with pytest.raises(ConfigValidationError):
        DVBS2Config(
            modulation=ModulationType.QPSK,
            code_rate=CodeRate.R_1_2,
            symbol_rate=10e6,
            sample_rate=15e6,  # Less than 2x symbol rate
        )
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/unit/test_config.py -v
```

Expected: ImportError

- [ ] **Step 3: Implement configuration management**

```python
# dvb_ng/core/config.py
"""Configuration management for DVB standards.

Compatible with Python 3.8+.
"""

from dataclasses import dataclass, field
from typing import Optional, Set, Tuple, Dict

from dvb_ng.core.types import (
    ModulationType,
    CodeRate,
    RollOff,
    FrameType,
)


class ConfigValidationError(ValueError):
    """Raised when configuration is invalid."""
    pass


# Valid MODCOD combinations for DVB-S2 (simplified list)
DVB_S2_VALID_MODCOD: Dict[ModulationType, Set[CodeRate]] = {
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
}


@dataclass
class DVBS2Config:
    """Configuration for DVB-S2 demodulation.
    
    Attributes:
        modulation: Modulation type (QPSK, 8PSK, 16APSK, 32APSK)
        code_rate: Forward error correction code rate
        rolloff: Root-raised cosine roll-off factor
        frame_type: FECFRAME length (normal or short)
        symbol_rate: Symbol rate in symbols/second
        sample_rate: Sample rate in samples/second
        frequency: Carrier frequency offset in Hz (0 for baseband)
        pilot_blocks: Whether to use pilot blocks (default True)
    """
    modulation: ModulationType = ModulationType.QPSK
    code_rate: CodeRate = CodeRate.R_1_2
    rolloff: RollOff = RollOff.R_0_20
    frame_type: FrameType = FrameType.NORMAL
    symbol_rate: Optional[float] = None
    sample_rate: Optional[float] = None
    frequency: float = 0.0
    pilot_blocks: bool = True
    
    def __post_init__(self):
        """Validate configuration after creation."""
        self.validate()
    
    def validate(self) -> None:
        """Validate configuration parameters.
        
        Raises:
            ConfigValidationError: If configuration is invalid.
        """
        # Check MODCOD validity
        if not self.is_valid_modcod():
            valid_rates = DVB_S2_VALID_MODCOD.get(self.modulation, set())
            valid_names = [r.name for r in valid_rates]
            raise ConfigValidationError(
                f"Invalid MODCOD: {self.modulation.value} with {self.code_rate.name}. "
                f"Valid code rates: {valid_names}"
            )
        
        # Check symbol rate
        if self.symbol_rate is not None and self.symbol_rate <= 0:
            raise ConfigValidationError(
                f"Symbol rate must be positive, got {self.symbol_rate}"
            )
        
        # Check sample rate
        if self.sample_rate is not None:
            if self.sample_rate <= 0:
                raise ConfigValidationError(
                    f"Sample rate must be positive, got {self.sample_rate}"
                )
            # Sample rate must be at least 2x symbol rate (Nyquist)
            if self.symbol_rate is not None:
                if self.sample_rate < 2 * self.symbol_rate:
                    raise ConfigValidationError(
                        f"Sample rate ({self.sample_rate}) must be at least "
                        f"2x symbol rate ({self.symbol_rate})"
                    )
    
    def is_valid_modcod(self) -> bool:
        """Check if modulation and code rate combination is valid."""
        valid_rates = DVB_S2_VALID_MODCOD.get(self.modulation, set())
        return self.code_rate in valid_rates
    
    def get_bits_per_symbol(self) -> int:
        """Get number of bits per symbol for current modulation."""
        bits_map = {
            ModulationType.QPSK: 2,
            ModulationType.PSK_8: 3,
            ModulationType.APSK_16: 4,
            ModulationType.APSK_32: 5,
        }
        return bits_map[self.modulation]
    
    def get_frame_length(self) -> int:
        """Get FECFRAME length in bits."""
        from dvb_ng.core.types import DVB_S2_FECFRAME_NORMAL, DVB_S2_FECFRAME_SHORT
        if self.frame_type == FrameType.NORMAL:
            return DVB_S2_FECFRAME_NORMAL
        else:
            return DVB_S2_FECFRAME_SHORT
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/unit/test_config.py -v
```

Expected: All 5 tests pass

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/core/config.py tests/unit/test_config.py
git commit -m "feat(core): add DVB-S2 configuration management"
```

---

## 2. I/O Module

### Task 2.1: IQ Data Reader

**Files:**
- Create: `dvb_ng/io/iq_reader.py`
- Test: `tests/unit/test_iq_reader.py`
- Create: `tests/fixtures/` (for test data files)

- [ ] **Step 1: Write IQ reader tests**

```python
# tests/unit/test_iq_reader.py
import numpy as np
import pytest
import tempfile
import os

from dvb_ng.io.iq_reader import (
    IQReader,
    InvalidDataError,
    UnsupportedFormatError,
)


class TestIQReader16BitIQ:
    """Tests for 16-bit IQ interleaved format."""
    
    def test_read_int16_iq_basic(self):
        """Test reading basic 16-bit IQ data."""
        # Create test data: I=1000, Q=2000
        raw_data = np.array([1000, 2000, 3000, 4000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.iq') as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            iq_data = reader.read_int16_iq(temp_path)
            
            assert len(iq_data) == 2
            assert iq_data[0] == pytest.approx(1000 + 2000j)
            assert iq_data[1] == pytest.approx(3000 + 4000j)
            assert iq_data.dtype == np.complex64
        finally:
            os.unlink(temp_path)
    
    def test_read_int16_iq_scaling(self):
        """Test IQ data is scaled to normalized range."""
        # Max int16 value
        max_val = 32767
        raw_data = np.array([max_val, max_val], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            iq_data = reader.read_int16_iq(temp_path, normalize=True)
            
            # Should be close to 1.0 + 1.0j
            assert abs(iq_data[0].real - 1.0) < 0.001
            assert abs(iq_data[0].imag - 1.0) < 0.001
        finally:
            os.unlink(temp_path)
    
    def test_read_int16_iq_empty_file(self):
        """Test reading empty file raises error."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            reader = IQReader()
            with pytest.raises(InvalidDataError):
                reader.read_int16_iq(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_read_int16_iq_odd_samples(self):
        """Test odd number of samples raises error."""
        # 3 samples (odd) - should fail
        raw_data = np.array([1000, 2000, 3000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            with pytest.raises(InvalidDataError):
                reader.read_int16_iq(temp_path)
        finally:
            os.unlink(temp_path)


class TestIQReader16BitReal:
    """Tests for 16-bit real IF signal format."""
    
    def test_read_int16_real_basic(self):
        """Test reading basic 16-bit real data."""
        raw_data = np.array([1000, 2000, 3000, 4000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            real_data = reader.read_int16_real(temp_path)
            
            assert len(real_data) == 4
            assert real_data[0] == pytest.approx(1000.0)
            assert real_data.dtype == np.float32
        finally:
            os.unlink(temp_path)
    
    def test_read_int16_real_to_complex(self):
        """Test converting real IF to complex baseband."""
        # Create simple cosine signal
        fs = 1e6
        fc = 100e3  # 100kHz IF
        t = np.arange(1000) / fs
        real_signal = np.cos(2 * np.pi * fc * t)
        
        # Scale to int16 range
        int_signal = (real_signal * 32767).astype(np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            int_signal.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            # Read and convert to complex baseband
            complex_data = reader.read_int16_real_to_complex(
                temp_path, 
                sample_rate=fs,
                if_frequency=fc
            )
            
            assert len(complex_data) > 0
            assert complex_data.dtype == np.complex64
        finally:
            os.unlink(temp_path)


class TestIQReaderAutoDetect:
    """Tests for automatic format detection."""
    
    def test_autodetect_iq_format(self):
        """Test auto-detection of IQ format."""
        raw_data = np.array([1000, 2000, 3000, 4000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.iq') as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            data, format_type = reader.read_auto(temp_path)
            
            assert format_type == "int16_iq"
            assert len(data) == 2
            assert data.dtype == np.complex64
        finally:
            os.unlink(temp_path)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/unit/test_iq_reader.py -v
```

Expected: ImportError

- [ ] **Step 3: Implement IQ reader**

```python
# dvb_ng/io/iq_reader.py
"""IQ data file readers supporting multiple formats.

Supports:
- 16-bit interleaved IQ (I0, Q0, I1, Q1, ...)
- 16-bit real IF signal (converted to complex baseband)
"""

import numpy as np
import os
from typing import Tuple, Optional
from enum import Enum


class InvalidDataError(ValueError):
    """Raised when data format is invalid."""
    pass


class UnsupportedFormatError(ValueError):
    """Raised when file format is not supported."""
    pass


class DataFormat(Enum):
    """Supported data formats."""
    INT16_IQ = "int16_iq"  # Interleaved I/Q samples
    INT16_REAL = "int16_real"  # Real IF samples
    FLOAT32_IQ = "float32_iq"  # 32-bit float interleaved
    FLOAT32_COMPLEX = "float32_complex"  # NumPy complex64 format


class IQReader:
    """Reader for IQ and IF signal data files.
    
    Supports automatic format detection based on file extension
    and content analysis.
    """
    
    def __init__(self):
        self._max_int16 = 32767.0
    
    def read_int16_iq(
        self, 
        filepath: str, 
        normalize: bool = True
    ) -> np.ndarray:
        """Read 16-bit interleaved IQ data.
        
        File format: int16[I0], int16[Q0], int16[I1], int16[Q1], ...
        
        Args:
            filepath: Path to binary file
            normalize: If True, scale by 1/32767 to normalize to [-1, 1]
            
        Returns:
            Complex64 array of shape (N,) where N is number of IQ samples
            
        Raises:
            InvalidDataError: If file is empty or has odd number of samples
            FileNotFoundError: If file doesn't exist
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Read raw data
        raw = np.fromfile(filepath, dtype=np.int16)
        
        if len(raw) == 0:
            raise InvalidDataError(f"File is empty: {filepath}")
        
        if len(raw) % 2 != 0:
            raise InvalidDataError(
                f"Odd number of samples ({len(raw)}). "
                f"IQ data must have even number of int16 values."
            )
        
        # Convert interleaved to complex
        # I samples are at even indices, Q at odd
        i_data = raw[0::2].astype(np.float32)
        q_data = raw[1::2].astype(np.float32)
        
        if normalize:
            i_data = i_data / self._max_int16
            q_data = q_data / self._max_int16
        
        complex_data = i_data + 1j * q_data
        
        return complex_data.astype(np.complex64)
    
    def read_int16_real(self, filepath: str) -> np.ndarray:
        """Read 16-bit real IF signal data.
        
        Args:
            filepath: Path to binary file
            
        Returns:
            Float32 array of real samples
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        raw = np.fromfile(filepath, dtype=np.int16)
        
        if len(raw) == 0:
            raise InvalidDataError(f"File is empty: {filepath}")
        
        return raw.astype(np.float32) / self._max_int16
    
    def read_int16_real_to_complex(
        self,
        filepath: str,
        sample_rate: float,
        if_frequency: float,
        bandwidth: Optional[float] = None,
    ) -> np.ndarray:
        """Read 16-bit real IF and convert to complex baseband.
        
        Uses Hilbert transform to create analytic signal, then
        frequency shifts to baseband.
        
        Args:
            filepath: Path to binary file
            sample_rate: Sample rate in Hz
            if_frequency: IF center frequency in Hz
            bandwidth: Optional signal bandwidth for filtering
            
        Returns:
            Complex64 array of baseband IQ samples
        """
        from scipy import signal
        
        # Read real IF signal
        real_if = self.read_int16_real(filepath)
        
        # Create analytic signal using Hilbert transform
        # This gives us the positive frequency components only
        analytic_signal = signal.hilbert(real_if)
        
        # Frequency shift to baseband
        # Multiply by exp(-j*2*pi*fc*t) to shift down
        t = np.arange(len(analytic_signal)) / sample_rate
        complex_baseband = analytic_signal * np.exp(
            -1j * 2 * np.pi * if_frequency * t
        )
        
        # Optional: Apply lowpass filter to remove images
        if bandwidth is not None:
            # Design lowpass filter
            nyquist = sample_rate / 2
            cutoff = bandwidth / 2 / nyquist
            b, a = signal.butter(5, cutoff, btype='low')
            # Apply filter to real and imag separately
            complex_baseband = signal.filtfilt(
                b, a, complex_baseband.real
            ) + 1j * signal.filtfilt(
                b, a, complex_baseband.imag
            )
        
        return complex_baseband.astype(np.complex64)
    
    def read_auto(self, filepath: str) -> Tuple[np.ndarray, str]:
        """Automatically detect and read file format.
        
        Detection order:
        1. Check file extension (.iq -> IQ, .real -> real)
        2. Check file size patterns
        3. Try IQ first, fallback to real
        
        Args:
            filepath: Path to binary file
            
        Returns:
            Tuple of (data_array, format_string)
        """
        ext = os.path.splitext(filepath)[1].lower()
        
        # Try extension-based detection first
        if ext in ['.iq', '.ciq']:
            return self.read_int16_iq(filepath), DataFormat.INT16_IQ.value
        elif ext in ['.real', '.if', '.bin']:
            return (
                self.read_int16_real(filepath), 
                DataFormat.INT16_REAL.value
            )
        
        # Size-based heuristics
        file_size = os.path.getsize(filepath)
        
        # If divisible by 4 (2 int16 per complex), likely IQ
        if file_size % 4 == 0 and file_size % 2 == 0:
            try:
                data = self.read_int16_iq(filepath)
                return data, DataFormat.INT16_IQ.value
            except InvalidDataError:
                pass
        
        # Default to real
        data = self.read_int16_real(filepath)
        return data, DataFormat.INT16_REAL.value
    
    def get_file_info(self, filepath: str) -> dict:
        """Get information about data file.
        
        Args:
            filepath: Path to file
            
        Returns:
            Dictionary with file metadata
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        file_size = os.path.getsize(filepath)
        
        info = {
            'filepath': filepath,
            'size_bytes': file_size,
            'size_samples_16bit': file_size // 2,
        }
        
        # Try to detect format
        try:
            _, format_type = self.read_auto(filepath)
            info['detected_format'] = format_type
            
            if format_type == DataFormat.INT16_IQ.value:
                info['iq_samples'] = file_size // 4
            else:
                info['real_samples'] = file_size // 2
        except Exception as e:
            info['detection_error'] = str(e)
        
        return info
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/unit/test_iq_reader.py -v
```

Expected: All tests pass

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/io/ tests/unit/test_iq_reader.py
git commit -m "feat(io): add IQ data reader with 16-bit format support"
```

---

## 3. DSP Module

### Task 3.1: Digital Down Converter (DDC)

**Files:**
- Create: `dvb_ng/dsp/ddc.py`
- Test: `tests/unit/test_ddc.py`

- [ ] **Step 1: Write DDC tests**

```python
# tests/unit/test_ddc.py
import numpy as np
import pytest

from dvb_ng.dsp.ddc import DigitalDownConverter


class TestDigitalDownConverter:
    """Tests for Digital Down Converter."""
    
    def test_frequency_shift_basic(self):
        """Test basic frequency shifting."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create a simple complex exponential at 100kHz
        fs = 1e6
        fc = 100e3
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * fc * t)
        
        # Shift down by 100kHz
        shifted = ddc.frequency_shift(signal, -fc)
        
        # Result should be approximately DC (constant)
        assert np.abs(shifted[-1] - shifted[0]) < 0.1
    
    def test_lowpass_filter(self):
        """Test lowpass filtering."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create signal with high frequency component
        fs = 1e6
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * 400e3 * t)  # 400kHz
        
        # Lowpass at 200kHz
        filtered = ddc.lowpass_filter(signal, cutoff_freq=200e3)
        
        # High frequency should be attenuated
        assert np.abs(filtered).mean() < 0.5
    
    def test_resample(self):
        """Test sample rate conversion."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create signal
        signal = np.random.randn(1000) + 1j * np.random.randn(1000)
        
        # Resample to half rate
        resampled = ddc.resample(signal, output_rate=500e3)
        
        # Output should be approximately half length
        assert abs(len(resampled) - 500) < 10
    
    def test_process_if_signal(self):
        """Test processing IF real signal."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create IF signal
        fs = 1e6
        fc = 200e3
        t = np.arange(2000) / fs
        if_signal = np.cos(2 * np.pi * fc * t).astype(np.float32)
        
        # Process to baseband
        baseband = ddc.process_if_signal(
            if_signal, 
            if_frequency=fc,
            output_rate=500e3
        )
        
        assert baseband.dtype == np.complex64
        assert len(baseband) < len(if_signal)  # Downsampled
    
    def test_process_complex_baseband(self):
        """Test processing complex baseband signal."""
        ddc = DigitalDownConverter(sample_rate=1e6)
        
        # Create baseband signal with some frequency offset
        fs = 1e6
        t = np.arange(1000) / fs
        signal = np.exp(1j * 2 * np.pi * 10e3 * t)  # 10kHz offset
        
        # Shift and resample
        output = ddc.process_complex(
            signal,
            frequency_offset=10e3,
            output_rate=500e3
        )
        
        assert output.dtype == np.complex64
        assert abs(len(output) - 500) < 10
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/unit/test_ddc.py -v
```

Expected: ImportError

- [ ] **Step 3: Implement DDC**

```python
# dvb_ng/dsp/ddc.py
"""Digital Down Converter for IF and complex baseband signals.

Converts signals from IF to baseband and handles sample rate conversion.
Compatible with Python 3.8+.
"""

import numpy as np
from scipy import signal
from typing import Optional, Tuple


class DigitalDownConverter:
    """Digital Down Converter for DVB signals.
    
    Handles:
    - Frequency shifting (mixing)
    - Lowpass filtering
    - Sample rate conversion
    - IF to baseband conversion
    """
    
    def __init__(self, sample_rate: float):
        """Initialize DDC.
        
        Args:
            sample_rate: Input sample rate in Hz
        """
        self.sample_rate = sample_rate
        self._nyquist = sample_rate / 2
    
    def frequency_shift(
        self, 
        data: np.ndarray, 
        frequency: float
    ) -> np.ndarray:
        """Shift signal frequency.
        
        Args:
            data: Complex input signal
            frequency: Frequency shift in Hz (positive = up, negative = down)
            
        Returns:
            Frequency-shifted complex signal
        """
        t = np.arange(len(data)) / self.sample_rate
        shift_factor = np.exp(-1j * 2 * np.pi * frequency * t)
        return (data * shift_factor).astype(np.complex64)
    
    def lowpass_filter(
        self,
        data: np.ndarray,
        cutoff_freq: float,
        order: int = 5,
    ) -> np.ndarray:
        """Apply Butterworth lowpass filter.
        
        Args:
            data: Input signal (real or complex)
            cutoff_freq: Cutoff frequency in Hz
            order: Filter order
            
        Returns:
            Filtered signal
        """
        # Normalize cutoff to Nyquist
        normalized_cutoff = cutoff_freq / self._nyquist
        
        # Design filter
        b, a = signal.butter(order, normalized_cutoff, btype='low')
        
        # Apply filter
        if np.iscomplexobj(data):
            # Filter real and imaginary separately
            real_filtered = signal.filtfilt(b, a, data.real)
            imag_filtered = signal.filtfilt(b, a, data.imag)
            return (real_filtered + 1j * imag_filtered).astype(np.complex64)
        else:
            return signal.filtfilt(b, a, data).astype(np.float32)
    
    def resample(
        self,
        data: np.ndarray,
        output_rate: float,
    ) -> np.ndarray:
        """Resample signal to new rate.
        
        Uses scipy.signal.resample_poly for rational resampling.
        
        Args:
            data: Input signal
            output_rate: Desired output sample rate
            
        Returns:
            Resampled signal
        """
        # Calculate resampling ratio
        ratio = output_rate / self.sample_rate
        
        # Use resample_poly for better performance
        # Find integer up/down factors
        from fractions import Fraction
        frac = Fraction(ratio).limit_denominator(1000)
        
        if np.iscomplexobj(data):
            real_resampled = signal.resample_poly(
                data.real, frac.numerator, frac.denominator
            )
            imag_resampled = signal.resample_poly(
                data.imag, frac.numerator, frac.denominator
            )
            return (real_resampled + 1j * imag_resampled).astype(np.complex64)
        else:
            return signal.resample_poly(
                data, frac.numerator, frac.denominator
            ).astype(np.float32)
    
    def process_if_signal(
        self,
        if_signal: np.ndarray,
        if_frequency: float,
        output_rate: Optional[float] = None,
        bandwidth: Optional[float] = None,
    ) -> np.ndarray:
        """Process IF real signal to complex baseband.
        
        Steps:
        1. Create analytic signal (Hilbert transform)
        2. Shift to baseband
        3. Lowpass filter
        4. Resample (optional)
        
        Args:
            if_signal: Real IF signal
            if_frequency: IF center frequency in Hz
            output_rate: Optional output sample rate
            bandwidth: Signal bandwidth for filtering
            
        Returns:
            Complex baseband signal
        """
        # Create analytic signal
        analytic = signal.hilbert(if_signal)
        
        # Shift to baseband
        baseband = self.frequency_shift(analytic, if_frequency)
        
        # Lowpass filter
        if bandwidth is not None:
            baseband = self.lowpass_filter(baseband, bandwidth / 2)
        
        # Resample if needed
        if output_rate is not None and output_rate != self.sample_rate:
            baseband = self.resample(baseband, output_rate)
            self.sample_rate = output_rate
            self._nyquist = output_rate / 2
        
        return baseband.astype(np.complex64)
    
    def process_complex(
        self,
        signal: np.ndarray,
        frequency_offset: float = 0.0,
        output_rate: Optional[float] = None,
        bandwidth: Optional[float] = None,
    ) -> np.ndarray:
        """Process complex baseband signal.
        
        Args:
            signal: Complex baseband signal
            frequency_offset: Frequency correction to apply
            output_rate: Optional output sample rate
            bandwidth: Signal bandwidth for filtering
            
        Returns:
            Processed complex signal
        """
        # Apply frequency correction
        if frequency_offset != 0:
            signal = self.frequency_shift(signal, frequency_offset)
        
        # Lowpass filter
        if bandwidth is not None:
            signal = self.lowpass_filter(signal, bandwidth / 2)
        
        # Resample if needed
        if output_rate is not None and output_rate != self.sample_rate:
            signal = self.resample(signal, output_rate)
            self.sample_rate = output_rate
            self._nyquist = output_rate / 2
        
        return signal.astype(np.complex64)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/unit/test_ddc.py -v
```

Expected: All tests pass

- [ ] **Step 5: Commit**

```bash
git add dvb_ng/dsp/ddc.py tests/unit/test_ddc.py
git commit -m "feat(dsp): add Digital Down Converter with IF and complex support"
```

---

## 4. Development Order Summary

### Phase 1: Foundation (Week 1)

| Task | Module | Priority | Est. Time |
|------|--------|----------|-----------|
| 0.1 | Project Setup | Critical | 1 day |
| 1.1 | Type Definitions | Critical | 1 day |
| 1.2 | Configuration | Critical | 1 day |
| 2.1 | IQ Reader | Critical | 2 days |
| 3.1 | DDC | High | 2 days |

**Milestone 1**: Infrastructure complete, can read and preprocess IQ data

### Phase 2: DSP Core (Week 2)

| Task | Module | Priority | Est. Time |
|------|--------|----------|-----------|
| 3.2 | RRC Filter | High | 1 day |
| 3.3 | Timing Recovery | High | 3 days |
| 3.4 | Carrier Recovery | High | 2 days |

**Milestone 2**: Signal synchronization working, symbol stream output

### Phase 3: FEC (Week 3-4)

| Task | Module | Priority | Est. Time |
|------|--------|----------|-----------|
| 4.1 | LDPC Decoder | Critical | 5 days |
| 4.2 | BCH Decoder | High | 2 days |
| 4.3 | Interleaver | High | 1 day |
| 4.4 | Scrambler | High | 1 day |

**Milestone 3**: FEC chain complete, can decode BBFrames

### Phase 4: DVB-S2 Integration (Week 5)

| Task | Module | Priority | Est. Time |
|------|--------|----------|-----------|
| 5.1 | PLHEADER Parser | High | 2 days |
| 5.2 | Demodulator Pipeline | Critical | 3 days |
| 5.3 | Signal Generator | High | 2 days |
| 5.4 | Integration Tests | Critical | 2 days |

**Milestone 4**: End-to-end DVB-S2 demodulation working

### Phase 5: Polish (Week 6+)

| Task | Module | Priority | Est. Time |
|------|--------|----------|-----------|
| 6.1 | CLI Tool | Medium | 2 days |
| 6.2 | Documentation | Medium | 2 days |
| 6.3 | Performance Optimization | Low | Ongoing |

---

## Dependencies

### Required (Runtime)

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | >=1.20.0 | Numerical computing |
| scipy | >=1.7.0 | Signal processing (Hilbert, filters) |
| click | >=8.0.0 | CLI interface |

### Optional (Development)

| Package | Version | Purpose |
|---------|---------|---------|
| pytest | >=7.0.0 | Testing framework |
| pytest-cov | >=3.0.0 | Coverage reporting |
| black | >=22.0.0 | Code formatting |
| flake8 | >=4.0.0 | Linting |
| matplotlib | >=3.5.0 | Signal visualization (optional) |

---

## Module Acceptance Criteria

### Core Module (types.py, config.py)

- [ ] All type aliases work with NumPy arrays
- [ ] Config validation rejects invalid MODCOD combinations
- [ ] 100% unit test coverage
- [ ] Type hints are Python 3.8 compatible (no `|` operator)

### IO Module (iq_reader.py)

- [ ] Can read 16-bit interleaved IQ files
- [ ] Can read 16-bit real IF files
- [ ] Auto-detect format from file extension
- [ ] Proper error handling for malformed files
- [ ] Hilbert transform converts IF to complex baseband
- [ ] >95% test coverage

### DSP Module (ddc.py)

- [ ] Frequency shift works correctly
- [ ] Lowpass filter attenuates high frequencies
- [ ] Resample maintains signal integrity
- [ ] IF processing produces valid complex baseband
- [ ] >90% test coverage

### FEC Module (ldpc/)

- [ ] Min-Sum decoder converges on valid codewords
- [ ] Decoder handles noisy input correctly
- [ ] Supports all DVB-S2 code rates
- [ ] Performance: decode <1ms per frame (baseline)
- [ ] >85% test coverage

### DVB-S2 Standard Module (standards/dvbs2/)

- [ ] End-to-end demodulation produces valid TS packets
- [ ] All MODCOD combinations supported
- [ ] Frame synchronization works at low SNR
- [ ] Integration tests with generated signals
- [ ] >80% test coverage

---

## Summary

**Plan Complete**

This plan provides a detailed roadmap for implementing DVB-ng. The modular design allows incremental development and testing. 

**Execution Options:**

1. **Subagent-Driven (recommended)** - Dispatch a fresh subagent per task, review between tasks, fast iteration
2. **Inline Execution** - Execute tasks in this session, batch execution with checkpoints

**Recommended starting point:** Task 0.1 (Project Structure Setup)
