"""Tests for IQ data reader - 16-bit formats."""

import numpy as np
import pytest
import tempfile
import os

from dvb_ng.io.iq_reader import (
    IQReader,
    InvalidDataError,
    DataFormat,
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
            assert iq_data[0] == pytest.approx(1000/32767 + 2000/32767*1j, rel=1e-5)
            assert iq_data[1] == pytest.approx(3000/32767 + 4000/32767*1j, rel=1e-5)
            assert iq_data.dtype == np.complex64
        finally:
            os.unlink(temp_path)
    
    def test_read_int16_iq_no_normalize(self):
        """Test reading 16-bit IQ without normalization."""
        raw_data = np.array([1000, 2000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            iq_data = reader.read_int16_iq(temp_path, normalize=False)
            
            assert iq_data[0].real == pytest.approx(1000.0)
            assert iq_data[0].imag == pytest.approx(2000.0)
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
    
    def test_read_int16_iq_file_not_found(self):
        """Test reading non-existent file raises error."""
        reader = IQReader()
        with pytest.raises(FileNotFoundError):
            reader.read_int16_iq("nonexistent_file.iq")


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
            assert real_data[0] == pytest.approx(1000.0 / 32767, rel=1e-5)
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
        """Test auto-detection of IQ format from .iq extension."""
        raw_data = np.array([1000, 2000, 3000, 4000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.iq') as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            data, format_type = reader.read_auto(temp_path)
            
            assert format_type == DataFormat.INT16_IQ.value
            assert len(data) == 2
            assert data.dtype == np.complex64
        finally:
            os.unlink(temp_path)
    
    def test_autodetect_real_format(self):
        """Test auto-detection of real format from .real extension."""
        raw_data = np.array([1000, 2000, 3000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.real') as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            data, format_type = reader.read_auto(temp_path)
            
            assert format_type == DataFormat.INT16_REAL.value
            assert len(data) == 3
            assert data.dtype == np.float32
        finally:
            os.unlink(temp_path)


class TestIQReaderFileInfo:
    """Tests for file information retrieval."""
    
    def test_get_file_info_iq(self):
        """Test getting info for IQ file."""
        raw_data = np.array([1000, 2000, 3000, 4000], dtype=np.int16)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.iq') as f:
            raw_data.tofile(f.name)
            temp_path = f.name
        
        try:
            reader = IQReader()
            info = reader.get_file_info(temp_path)
            
            assert info['filepath'] == temp_path
            assert info['size_bytes'] == 8  # 4 x int16
            assert info['detected_format'] == DataFormat.INT16_IQ.value
            assert info['iq_samples'] == 2
        finally:
            os.unlink(temp_path)
